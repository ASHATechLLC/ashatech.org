/**
 * A stand-in for the WebNN API, injected before the app loads.
 *
 * The container running these tests has no neural accelerator, so the real
 * NPU path would never execute. This mock implements enough of WebNN -
 * MLGraphBuilder with gemm/tanh, and both the older `context.compute()` and
 * the newer `createTensor()`/`dispatch()` entry points - to exercise the
 * graph construction, weight layout, batching and tail padding for real.
 *
 * Configure before load with window.__webnnMock = {
 *   devices: ['npu'],        // which deviceTypes succeed
 *   mode: 'compute',         // 'compute' | 'dispatch'
 *   corrupt: false,          // return deliberately wrong numbers
 * }
 */
(() => {
  const config = Object.assign(
    { devices: ['npu'], mode: 'compute', corrupt: false },
    window.__webnnMock || {},
  );
  window.__webnnMockCalls = { contexts: [], builds: 0, dispatches: 0, computes: 0 };

  const shapeOf = (desc) => desc.shape || desc.dimensions;

  class MockGraphBuilder {
    constructor(context) { this.context = context; }

    input(name, desc) {
      return { kind: 'input', name, shape: shapeOf(desc) };
    }

    constant(desc, data) {
      const shape = shapeOf(desc);
      const expected = shape.reduce((a, b) => a * b, 1);
      if (data.length !== expected) {
        throw new Error(`constant data length ${data.length} != shape ${shape.join('x')}`);
      }
      return { kind: 'constant', shape, data: Float32Array.from(data) };
    }

    gemm(a, b, options = {}) {
      const [, k1] = a.shape;
      const [k2, n] = b.shape;
      if (k1 !== k2) throw new Error(`gemm shape mismatch ${a.shape} x ${b.shape}`);
      return { kind: 'gemm', a, b, c: options.c, shape: [a.shape[0], n] };
    }

    tanh(x) { return { kind: 'tanh', x, shape: x.shape }; }

    async build(outputs) {
      window.__webnnMockCalls.builds++;
      return { outputs, _mock: true };
    }
  }

  function evaluate(node, inputs) {
    switch (node.kind) {
      case 'input': {
        const data = inputs[node.name];
        if (!data) throw new Error(`missing input ${node.name}`);
        return { shape: node.shape, data: Float32Array.from(data) };
      }
      case 'constant':
        return { shape: node.shape, data: node.data };
      case 'tanh': {
        const x = evaluate(node.x, inputs);
        const out = new Float32Array(x.data.length);
        for (let i = 0; i < out.length; i++) out[i] = Math.tanh(x.data[i]);
        return { shape: x.shape, data: out };
      }
      case 'gemm': {
        const a = evaluate(node.a, inputs);
        const b = evaluate(node.b, inputs);
        const [m, k] = a.shape;
        const [, n] = b.shape;
        const out = new Float32Array(m * n);
        let bias = null;
        if (node.c) {
          const c = evaluate(node.c, inputs);
          bias = c.data;
          const biasLength = c.shape.reduce((x, y) => x * y, 1);
          if (biasLength !== n && biasLength !== 1 && biasLength !== m * n) {
            throw new Error(`bias of ${c.shape.join('x')} not broadcastable to ${m}x${n}`);
          }
        }
        for (let r = 0; r < m; r++) {
          for (let col = 0; col < n; col++) {
            let sum = bias ? bias[bias.length === 1 ? 0 : (bias.length === n ? col : r * n + col)] : 0;
            for (let i = 0; i < k; i++) sum += a.data[r * k + i] * b.data[i * n + col];
            out[r * n + col] = sum;
          }
        }
        return { shape: [m, n], data: out };
      }
      default:
        throw new Error(`unsupported op ${node.kind}`);
    }
  }

  function runGraph(graph, inputs) {
    const result = {};
    for (const [name, node] of Object.entries(graph.outputs)) {
      const value = evaluate(node, inputs);
      const data = value.data;
      if (config.corrupt) for (let i = 0; i < data.length; i++) data[i] = data[i] * 0.5 + 0.2;
      result[name] = data;
    }
    return result;
  }

  class MockTensor {
    constructor(desc) {
      this.shape = shapeOf(desc);
      this.data = new Float32Array(this.shape.reduce((a, b) => a * b, 1));
      this.destroyed = false;
    }
    destroy() { this.destroyed = true; }
  }

  class MockContext {
    constructor(deviceType) { this.deviceType = deviceType; }

    // Older spec shape.
    async compute(graph, inputs, outputs) {
      window.__webnnMockCalls.computes++;
      const computed = runGraph(graph, inputs);
      for (const [name, buffer] of Object.entries(outputs)) {
        buffer.set(computed[name].subarray(0, buffer.length));
      }
      return { outputs };
    }
  }

  class MockDispatchContext {
    constructor(deviceType) { this.deviceType = deviceType; }

    async createTensor(desc) { return new MockTensor(desc); }

    writeTensor(tensor, data) {
      if (tensor.destroyed) throw new Error('write to destroyed tensor');
      tensor.data.set(data.subarray(0, tensor.data.length));
    }

    dispatch(graph, inputs, outputs) {
      window.__webnnMockCalls.dispatches++;
      const flat = {};
      for (const [name, tensor] of Object.entries(inputs)) flat[name] = tensor.data;
      const computed = runGraph(graph, flat);
      for (const [name, tensor] of Object.entries(outputs)) {
        tensor.data.set(computed[name].subarray(0, tensor.data.length));
      }
    }

    async readTensor(tensor) {
      if (tensor.destroyed) throw new Error('read from destroyed tensor');
      return tensor.data.slice().buffer;
    }
  }

  window.MLGraphBuilder = MockGraphBuilder;
  navigator.ml = {
    async createContext(options = {}) {
      const device = options.deviceType || 'cpu';
      window.__webnnMockCalls.contexts.push(device);
      if (!config.devices.includes(device)) {
        throw new Error(`mock: device ${device} not available`);
      }
      return config.mode === 'dispatch'
        ? new MockDispatchContext(device)
        : new MockContext(device);
    },
  };
})();
