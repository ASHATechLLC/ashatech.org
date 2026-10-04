/**
 * Multilayer perceptron: weight format, and a plain-JS reference
 * implementation used both by the trainer and as the final runtime fallback.
 *
 * The architecture is deliberately limited to dense layers with tanh
 * activations, because that maps one-to-one onto WebNN's `gemm` and `tanh`
 * operators and therefore onto an NPU graph without any unsupported ops.
 */

export const DEFAULT_SHAPE = [26, 48, 48, 18];

/** Row-major dense layer: output = activation(input @ weights + bias). */
export function createLayer(inDim, outDim, activation = 'tanh', rng = Math.random) {
  // Xavier/Glorot initialisation keeps tanh units out of saturation.
  const limit = Math.sqrt(6 / (inDim + outDim));
  const weights = new Float64Array(inDim * outDim);
  for (let i = 0; i < weights.length; i++) weights[i] = (rng() * 2 - 1) * limit;
  return { inDim, outDim, activation, weights, bias: new Float64Array(outDim) };
}

export function activate(x, kind) {
  switch (kind) {
    case 'tanh': return Math.tanh(x);
    case 'relu': return x > 0 ? x : 0;
    case 'linear': return x;
    default: throw new Error(`unknown activation ${kind}`);
  }
}

export function activateDerivative(y, kind) {
  switch (kind) {
    case 'tanh': return 1 - y * y;          // y is already tanh(x)
    case 'relu': return y > 0 ? 1 : 0;
    case 'linear': return 1;
    default: throw new Error(`unknown activation ${kind}`);
  }
}

/** Build a fresh network for a layer-size list such as [26, 48, 48, 18]. */
export function createModel(shape = DEFAULT_SHAPE, rng = Math.random) {
  const layers = [];
  for (let i = 0; i < shape.length - 1; i++) {
    layers.push(createLayer(shape[i], shape[i + 1], 'tanh', rng));
  }
  return { featureDim: shape[0], paramDim: shape[shape.length - 1], layers };
}

/** Forward pass over one input vector. Returns the output activations. */
export function forward(model, input) {
  let current = input;
  for (const layer of model.layers) {
    const out = new Float64Array(layer.outDim);
    const { weights, bias, inDim, outDim, activation } = layer;
    for (let o = 0; o < outDim; o++) {
      let sum = bias[o];
      for (let i = 0; i < inDim; i++) sum += current[i] * weights[i * outDim + o];
      out[o] = activate(sum, activation);
    }
    current = out;
  }
  return current;
}

/**
 * Forward pass over a batch laid out row-major as [n * featureDim].
 * Returns [n * paramDim]. This is the same shape the NPU path uses, so the
 * fallback and the accelerated path are interchangeable.
 */
export function forwardBatch(model, batch, n) {
  const { featureDim, paramDim } = model;
  const out = new Float32Array(n * paramDim);
  const row = new Float64Array(featureDim);
  for (let r = 0; r < n; r++) {
    for (let i = 0; i < featureDim; i++) row[i] = batch[r * featureDim + i];
    const y = forward(model, row);
    for (let o = 0; o < paramDim; o++) out[r * paramDim + o] = y[o];
  }
  return out;
}

/** Serialise to the JSON format shipped in apps/master/model/. */
export function serialiseModel(model, meta = {}) {
  return {
    version: 1,
    featureDim: model.featureDim,
    paramDim: model.paramDim,
    ...meta,
    layers: model.layers.map((l) => ({
      shape: [l.inDim, l.outDim],
      activation: l.activation,
      weights: Array.from(l.weights, (v) => Math.round(v * 1e6) / 1e6),
      bias: Array.from(l.bias, (v) => Math.round(v * 1e6) / 1e6),
    })),
  };
}

/** Parse the shipped JSON back into a usable model. */
export function loadModel(json) {
  if (!json || !Array.isArray(json.layers)) throw new Error('invalid model file');
  const layers = json.layers.map((l) => {
    const [inDim, outDim] = l.shape;
    if (l.weights.length !== inDim * outDim) {
      throw new Error(`layer weight count ${l.weights.length} != ${inDim}x${outDim}`);
    }
    if (l.bias.length !== outDim) {
      throw new Error(`layer bias count ${l.bias.length} != ${outDim}`);
    }
    return {
      inDim,
      outDim,
      activation: l.activation || 'tanh',
      weights: Float64Array.from(l.weights),
      bias: Float64Array.from(l.bias),
    };
  });
  const model = {
    featureDim: json.featureDim ?? layers[0].inDim,
    paramDim: json.paramDim ?? layers[layers.length - 1].outDim,
    layers,
    meta: {
      trainedAt: json.trainedAt,
      samples: json.samples,
      valLoss: json.valLoss,
      teacher: json.teacher,
    },
  };
  if (model.layers[0].inDim !== model.featureDim) throw new Error('input dim mismatch');
  return model;
}

/** Total parameter count, for display. */
export function parameterCount(model) {
  return model.layers.reduce((n, l) => n + l.weights.length + l.bias.length, 0);
}
