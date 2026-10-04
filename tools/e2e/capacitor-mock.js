/**
 * Stand-in for the Capacitor native bridge and the Core ML plugin.
 *
 * This container cannot build or run Apple code, so the real plugin is never
 * exercised here. The mock implements the same contract the Swift side does —
 * base64 little-endian float32 in and out, the same info() fields — so the
 * JavaScript half (packing, batching, shape checks, verification, fallback)
 * is tested for real.
 *
 * Configure before load with window.__capacitorMock = {
 *   native: true,          // pretend to be a native shell
 *   plugin: true,          // register the AshaProfiler plugin
 *   available: true,       // the plugin reports a loaded model
 *   corrupt: false,        // return deliberately wrong numbers
 *   featureDim: 26, paramDim: 18,
 *   accessor: 'register',  // 'register' | 'plugins'
 * }
 */
(() => {
  const config = Object.assign({
    native: true, plugin: true, available: true, corrupt: false,
    featureDim: 26, paramDim: 18, accessor: 'register',
  }, window.__capacitorMock || {});

  window.__capacitorMockCalls = { info: 0, predict: 0, rows: [] };

  let weights = null;
  async function ensureWeights() {
    if (weights) return weights;
    const json = await (await fetch('../../apps/master/model/profiler.json')).json();
    weights = json.layers.map((l) => ({
      inDim: l.shape[0], outDim: l.shape[1],
      w: Float64Array.from(l.weights), b: Float64Array.from(l.bias),
    }));
    return weights;
  }

  function forward(layers, input) {
    let cur = input;
    for (const layer of layers) {
      const out = new Float64Array(layer.outDim);
      for (let o = 0; o < layer.outDim; o++) {
        let sum = layer.b[o];
        for (let i = 0; i < layer.inDim; i++) sum += cur[i] * layer.w[i * layer.outDim + o];
        out[o] = Math.tanh(sum);
      }
      cur = out;
    }
    return cur;
  }

  const AshaProfiler = {
    async info() {
      window.__capacitorMockCalls.info++;
      await ensureWeights();
      return {
        available: config.available,
        featureDim: config.featureDim,
        paramDim: config.paramDim,
        computeUnits: 'all',
        source: 'mock mlmodelc',
        error: config.available ? '' : 'model not found in bundle',
      };
    },
    async predict({ features, rows }) {
      window.__capacitorMockCalls.predict++;
      window.__capacitorMockCalls.rows.push(rows);
      const layers = await ensureWeights();

      const binary = atob(features);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      const input = new Float32Array(bytes.buffer);
      const featureDim = layers[0].inDim;
      if (input.length !== rows * featureDim) {
        throw new Error(`mock: expected ${rows * featureDim} values, got ${input.length}`);
      }

      const paramDim = layers[layers.length - 1].outDim;
      const out = new Float32Array(rows * paramDim);
      const row = new Float64Array(featureDim);
      for (let r = 0; r < rows; r++) {
        for (let i = 0; i < featureDim; i++) row[i] = input[r * featureDim + i];
        const y = forward(layers, row);
        for (let o = 0; o < paramDim; o++) {
          out[r * paramDim + o] = config.corrupt ? y[o] * 0.5 + 0.2 : y[o];
        }
      }

      const outBytes = new Uint8Array(out.buffer);
      let b64 = '';
      const chunk = 0x8000;
      for (let i = 0; i < outBytes.length; i += chunk) {
        b64 += String.fromCharCode.apply(null, outBytes.subarray(i, i + chunk));
      }
      return { params: btoa(b64), rows, ms: 1.2 };
    },
  };

  const plugins = {};
  if (config.plugin) plugins.AshaProfiler = AshaProfiler;

  window.Capacitor = {
    isNativePlatform: () => config.native,
    getPlatform: () => 'ios',
    Plugins: config.accessor === 'plugins' ? plugins : {},
    registerPlugin: config.accessor === 'register'
      ? (name) => {
        if (name === 'AshaProfiler' && config.plugin) return AshaProfiler;
        throw new Error(`mock: no plugin named ${name}`);
      }
      : undefined,
  };
})();
