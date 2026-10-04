#!/usr/bin/env python3
"""
Converts the trained profiler weights into a Core ML model, so that on Apple
hardware the network runs through the Neural Engine rather than in JavaScript.

    python3 tools/export-coreml.py

Writes mobile/ios/App/App/AshaProfiler.mlmodel.

Note on weight layout: the JSON stores each layer row-major as
[inputDim][outputDim], because that is what WebNN's gemm wants. Core ML's
inner_product wants [outputDim][inputDim]. Getting that transpose backwards
produces a model that runs perfectly and returns nonsense, so this script
verifies its own output against reference vectors generated from the
JavaScript implementation before writing anything.
"""

import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_JSON = os.path.join(REPO, "apps", "master", "model", "profiler.json")
OUT_DIR = os.path.join(REPO, "mobile", "ios", "App", "App")
OUT_PATH = os.path.join(OUT_DIR, "AshaProfiler.mlmodel")
REFERENCE = os.path.join(REPO, "tools", "test", "profiler-reference.json")


def load_layers():
    with open(MODEL_JSON) as handle:
        model = json.load(handle)
    layers = []
    for layer in model["layers"]:
        in_dim, out_dim = layer["shape"]
        weights = np.array(layer["weights"], dtype=np.float32).reshape(in_dim, out_dim)
        bias = np.array(layer["bias"], dtype=np.float32)
        layers.append({"in": in_dim, "out": out_dim, "W": weights, "b": bias,
                       "activation": layer.get("activation", "tanh")})
    return model, layers


def forward(layers, x):
    """Reference forward pass, matching apps/master/js/nn/mlp.js."""
    current = np.asarray(x, dtype=np.float32)
    for layer in layers:
        current = np.tanh(current @ layer["W"] + layer["b"])
    return current


def build(model, layers):
    import coremltools as ct
    from coremltools.models import datatypes
    from coremltools.models.neural_network import NeuralNetworkBuilder

    feature_dim = model["featureDim"]
    param_dim = model["paramDim"]

    builder = NeuralNetworkBuilder(
        [("features", datatypes.Array(feature_dim))],
        [("params", datatypes.Array(param_dim))],
        disable_rank5_shape_mapping=True,
    )

    name = "features"
    for index, layer in enumerate(layers):
        fc = f"fc{index}"
        act = f"act{index}"
        is_last = index == len(layers) - 1
        builder.add_inner_product(
            name=fc,
            # Core ML wants [output][input]; the JSON is [input][output].
            W=layer["W"].T.copy(),
            b=layer["b"],
            input_channels=layer["in"],
            output_channels=layer["out"],
            has_bias=True,
            input_name=name,
            output_name=fc,
        )
        builder.add_activation(
            name=act,
            non_linearity="TANH",
            input_name=fc,
            output_name="params" if is_last else act,
        )
        name = "params" if is_last else act

    spec = builder.spec
    spec.description.metadata.shortDescription = (
        "Asha Master mastering profiler: 26 analysis features in, 18 chain "
        "parameters out. Distilled from the rulebook in "
        "apps/master/js/nn/rulebook.js."
    )
    spec.description.metadata.author = "Asha Technology LLC"
    spec.description.metadata.license = "See repository"
    return ct.models.MLModel(spec)


def extract_from_spec(spec):
    """Read the weights back out of the built spec, as Core ML stores them."""
    layers = []
    pending = None
    for layer in spec.neuralNetwork.layers:
        kind = layer.WhichOneof("layer")
        if kind == "innerProduct":
            ip = layer.innerProduct
            w = np.array(ip.weights.floatValue, dtype=np.float32)
            w = w.reshape(int(ip.outputChannels), int(ip.inputChannels))
            pending = {"W": w.T, "b": np.array(ip.bias.floatValue, dtype=np.float32)}
        elif kind == "activation":
            assert layer.activation.WhichOneof("NonlinearityType") == "tanh", "expected tanh"
            assert pending is not None, "activation without a preceding layer"
            layers.append(pending)
            pending = None
    assert pending is None, "dangling inner product without activation"
    return layers


def main():
    model, layers = load_layers()
    coreml = build(model, layers)

    # Verify the spec round-trips to the same arithmetic as the JS model.
    rebuilt = extract_from_spec(coreml.get_spec())
    if len(rebuilt) != len(layers):
        sys.exit(f"layer count mismatch: {len(rebuilt)} vs {len(layers)}")

    rng = np.random.default_rng(7)
    probes = rng.uniform(-1, 1, size=(64, model["featureDim"])).astype(np.float32)
    worst = 0.0
    for probe in probes:
        expected = forward(layers, probe)
        actual = forward(rebuilt, probe)
        worst = max(worst, float(np.max(np.abs(expected - actual))))
    if worst > 1e-5:
        sys.exit(f"spec weights do not reproduce the reference: max diff {worst}")
    print(f"spec round-trip matches the reference implementation (max diff {worst:.2e})")

    # Cross-check against vectors produced by the JavaScript implementation,
    # which is what the web app actually runs.
    if os.path.exists(REFERENCE):
        with open(REFERENCE) as handle:
            reference = json.load(handle)
        worst_js = 0.0
        for case in reference["cases"]:
            expected = np.array(case["output"], dtype=np.float32)
            actual = forward(rebuilt, np.array(case["input"], dtype=np.float32))
            worst_js = max(worst_js, float(np.max(np.abs(expected - actual))))
        if worst_js > 1e-4:
            sys.exit(f"Core ML weights disagree with JavaScript: max diff {worst_js}")
        print(f"matches JavaScript reference vectors (max diff {worst_js:.2e})")
    else:
        print(f"note: {REFERENCE} missing, skipped the JavaScript cross-check")

    os.makedirs(OUT_DIR, exist_ok=True)
    coreml.save(OUT_PATH)
    size = os.path.getsize(OUT_PATH)
    print(f"wrote {OUT_PATH} ({size / 1024:.1f} kB)")


if __name__ == "__main__":
    main()
