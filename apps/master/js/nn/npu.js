/**
 * WebNN execution backend.
 *
 * WebNN is the browser API that exposes a device's neural accelerator - the
 * NPU on recent Intel/AMD/Qualcomm laptops, the Neural Engine on Apple
 * silicon - to web code. We ask for it explicitly, fall back to the GPU, then
 * to WebNN's own CPU device, and finally to plain JavaScript.
 *
 * The API has changed shape more than once (`dimensions` vs `shape`,
 * `context.compute()` vs `createTensor()` + `dispatch()`), and it is still
 * behind a flag in some browsers, so every call here is capability-probed
 * rather than assumed. Nothing in the app depends on it succeeding: the
 * profiler produces identical decisions on the JavaScript path, only slower.
 */

import { forwardBatch, parameterCount } from './mlp.js';
import { createNativeRunner, isNativeShell } from './native.js';

/** Rows per dispatch. The graph is compiled once for this fixed batch. */
export const CHUNK = 128;

const DEVICE_PREFERENCE = ['npu', 'gpu', 'cpu'];

export function webnnAvailable() {
  return typeof navigator !== 'undefined'
    && typeof navigator.ml?.createContext === 'function'
    && typeof MLGraphBuilder !== 'undefined';
}

/** Operand descriptor, tolerating both the old and new spec spellings. */
function desc(shape) {
  return { dataType: 'float32', type: 'float32', shape, dimensions: shape };
}

/**
 * Build the dense network as a WebNN graph for a fixed batch size.
 * Every layer is gemm + tanh, which all WebNN backends implement.
 */
async function buildGraph(context, model, batch) {
  const builder = new MLGraphBuilder(context);
  const input = builder.input('input', desc([batch, model.featureDim]));
  let x = input;
  for (let i = 0; i < model.layers.length; i++) {
    const layer = model.layers[i];
    // Weights are stored row-major [inDim, outDim], which is exactly what
    // gemm wants for x @ W, so no transpose is needed.
    const w = builder.constant(
      desc([layer.inDim, layer.outDim]),
      new Float32Array(layer.weights),
    );
    const b = builder.constant(desc([1, layer.outDim]), new Float32Array(layer.bias));
    x = builder.tanh(builder.gemm(x, w, { c: b }));
  }
  const graph = await builder.build({ output: x });
  return { graph, batch };
}

/**
 * Create an accelerated runner, or return null if WebNN cannot serve us.
 *
 * `notes` is filled in with the reason each device was passed over. The
 * caller keeps it even when this returns null, so the diagnostics can say
 * *why* we are on the fallback - "device returned wrong numbers" and "no
 * WebNN at all" are very different situations to debug.
 *
 * @returns {Promise<null|{device:string, run:Function, dispose:Function, info:object}>}
 */
export async function createNpuRunner(model, options = {}, notes = []) {
  if (!webnnAvailable()) {
    notes.push('WebNN API not present in this browser');
    return null;
  }
  const wanted = options.devices || DEVICE_PREFERENCE;

  for (const deviceType of wanted) {
    let context;
    try {
      context = await navigator.ml.createContext({
        deviceType,
        powerPreference: deviceType === 'npu' ? 'low-power' : 'high-performance',
      });
    } catch (err) {
      notes.push(`${deviceType}: context failed (${err.message})`);
      continue;
    }
    if (!context) {
      notes.push(`${deviceType}: no context`);
      continue;
    }

    try {
      const batched = await buildGraph(context, model, CHUNK);
      const single = await buildGraph(context, model, 1);
      const style = await detectComputeStyle(context);
      if (!style) {
        notes.push(`${deviceType}: no usable compute entry point`);
        continue;
      }

      const runner = {
        device: deviceType,
        style,
        info: {
          device: deviceType,
          style,
          parameters: parameterCount(model),
          chunk: CHUNK,
          notes,
        },
        async run(batch, rows) {
          return runGraphs(context, style, { batched, single }, model, batch, rows);
        },
        dispose() {
          // MLGraph has no explicit teardown; drop references so the
          // implementation can release device memory.
          batched.graph = null;
          single.graph = null;
        },
      };

      // Verify against the JS reference before trusting it with real audio.
      // A silently wrong accelerator is worse than no accelerator.
      const probe = new Float32Array(model.featureDim * 3);
      for (let i = 0; i < probe.length; i++) probe[i] = Math.sin(i * 0.7) * 0.6;
      const got = await runner.run(probe, 3);
      const want = forwardBatch(model, probe, 3);
      let maxDiff = 0;
      for (let i = 0; i < want.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(got[i] - want[i]));
      }
      runner.info.verification = maxDiff;
      // float32 on an NPU may use reduced internal precision; anything past
      // this is a real mismatch, not rounding.
      if (!(maxDiff < 0.02)) {
        notes.push(`${deviceType}: output mismatch vs reference (${maxDiff.toFixed(4)})`);
        runner.dispose();
        continue;
      }
      return runner;
    } catch (err) {
      notes.push(`${deviceType}: ${err.message}`);
    }
  }
  return null;
}

/** Work out which compute API this implementation offers. */
async function detectComputeStyle(context) {
  if (typeof context.createTensor === 'function' && typeof context.dispatch === 'function') {
    return 'dispatch';
  }
  if (typeof context.compute === 'function') return 'compute';
  return null;
}

async function runGraphs(context, style, graphs, model, batch, rows) {
  const { featureDim, paramDim } = model;
  const out = new Float32Array(rows * paramDim);
  let row = 0;
  while (row < rows) {
    const remaining = rows - row;
    // Use the batch-1 graph for a lone row, otherwise the chunked graph with
    // zero padding on the tail.
    const useSingle = remaining === 1;
    const target = useSingle ? graphs.single : graphs.batched;
    const size = target.batch;
    const take = Math.min(size, remaining);
    const inBuf = new Float32Array(size * featureDim);
    inBuf.set(batch.subarray(row * featureDim, (row + take) * featureDim));
    const result = await execute(context, style, target.graph, inBuf, size * paramDim);
    out.set(result.subarray(0, take * paramDim), row * paramDim);
    row += take;
  }
  return out;
}

async function execute(context, style, graph, inBuf, outLength) {
  if (style === 'compute') {
    const outputs = { output: new Float32Array(outLength) };
    const res = await context.compute(graph, { input: inBuf }, outputs);
    const got = (res && res.outputs ? res.outputs.output : null) || outputs.output;
    return got;
  }
  // MLTensor path.
  const inTensor = await context.createTensor({
    dataType: 'float32',
    shape: [inBuf.length],
    dimensions: [inBuf.length],
    writable: true,
  });
  const outTensor = await context.createTensor({
    dataType: 'float32',
    shape: [outLength],
    dimensions: [outLength],
    readable: true,
  });
  try {
    context.writeTensor(inTensor, inBuf);
    context.dispatch(graph, { input: inTensor }, { output: outTensor });
    const buffer = await context.readTensor(outTensor);
    return new Float32Array(buffer);
  } finally {
    inTensor.destroy?.();
    outTensor.destroy?.();
  }
}

/**
 * Pick the best available backend and return a uniform runner.
 * Always succeeds: the JavaScript path is the floor.
 */
export async function createRunner(model, options = {}) {
  const notes = [];
  if (options.forceJs !== true) {
    // Inside the native shell Core ML is the only route to the Neural
    // Engine, so it is tried before WebNN (which WebKit does not implement).
    try {
      const native = await createNativeRunner(model, options, notes);
      if (native) return native;
    } catch (err) {
      notes.push(`native backend error: ${err.message}`);
    }
    try {
      const npu = await createNpuRunner(model, options, notes);
      if (npu) return npu;
    } catch (err) {
      // Fall through to JS; a broken accelerator must not break mastering.
      notes.push(`WebNN error: ${err.message}`);
      console.warn('WebNN unavailable, using JavaScript inference:', err);
    }
  }
  return {
    device: 'javascript',
    info: {
      device: 'javascript',
      style: 'scalar',
      parameters: parameterCount(model),
      chunk: CHUNK,
      notes: options.forceJs
        ? ['forced by caller']
        : (notes.length ? notes : ['no WebNN device available']),
    },
    async run(batch, rows) {
      return forwardBatch(model, batch, rows);
    },
    dispose() {},
  };
}

/** Human-readable description of what ended up running the model. */
export function describeDevice(info) {
  switch (info.device) {
    case 'coreml': return 'Neural Engine (Core ML)';
    case 'npu': return 'NPU (WebNN neural accelerator)';
    case 'gpu': return 'GPU (WebNN)';
    case 'cpu': return 'CPU (WebNN optimised)';
    default: return 'CPU (JavaScript)';
  }
}
