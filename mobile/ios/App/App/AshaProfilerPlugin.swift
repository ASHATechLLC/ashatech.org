//
//  AshaProfilerPlugin.swift
//  Asha Master
//
//  Bridges the mastering profiler to Core ML so that on Apple hardware the
//  network runs on the Neural Engine rather than in JavaScript.
//
//  WebNN — the browser API the web build uses to reach a neural accelerator —
//  does not exist in WebKit, and every browser and WebView on iOS is WebKit.
//  So inside a WKWebView there is no route to the ANE at all. This plugin is
//  that route.
//
//  Honest note on scale: the model is ~4,500 parameters and runs in single
//  digit milliseconds either way. This exists because it is the correct place
//  for the work and because it scales if the model grows — not because it
//  makes today's mastering noticeably faster. The expensive parts are the FFT
//  analysis and the offline render passes.
//
//  Data crosses the bridge as base64 little-endian float32 rather than JSON
//  numbers: a few hundred sections is ~13,000 values per run.
//

import Foundation
import Capacitor
import CoreML

@objc(AshaProfilerPlugin)
public class AshaProfilerPlugin: CAPPlugin, CAPBridgedPlugin {

    public let identifier = "AshaProfilerPlugin"
    public let jsName = "AshaProfiler"
    public let pluginMethods: [CAPPluginMethod] = [
        CAPPluginMethod(name: "info", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "predict", returnType: CAPPluginReturnPromise)
    ]

    private var model: MLModel?
    private var loadError: String?
    private var modelSource: String = "not loaded"
    private let featureDim = 26
    private let paramDim = 18
    private let inputName = "features"
    private let outputName = "params"
    private let loadQueue = DispatchQueue(label: "org.ashatech.master.profiler")

    // MARK: - Model loading

    /// Loads the compiled model from the bundle, compiling the raw .mlmodel
    /// at runtime if Xcode's build step did not produce an .mlmodelc.
    private func ensureModel() -> MLModel? {
        if let model = model { return model }
        if loadError != nil { return nil }

        let configuration = MLModelConfiguration()
        // .all lets Core ML schedule onto the Neural Engine where it can.
        configuration.computeUnits = .all

        do {
            if let compiled = Bundle.main.url(forResource: "AshaProfiler", withExtension: "mlmodelc") {
                let loaded = try MLModel(contentsOf: compiled, configuration: configuration)
                model = loaded
                modelSource = "bundled mlmodelc"
                return loaded
            }
            if let raw = Bundle.main.url(forResource: "AshaProfiler", withExtension: "mlmodel") {
                let compiled = try MLModel.compileModel(at: raw)
                let loaded = try MLModel(contentsOf: compiled, configuration: configuration)
                model = loaded
                modelSource = "compiled at runtime"
                return loaded
            }
            loadError = "AshaProfiler model not found in the app bundle"
        } catch {
            loadError = "could not load model: \(error.localizedDescription)"
        }
        return nil
    }

    // MARK: - Plugin methods

    @objc func info(_ call: CAPPluginCall) {
        loadQueue.async {
            let available = self.ensureModel() != nil
            call.resolve([
                "available": available,
                "featureDim": self.featureDim,
                "paramDim": self.paramDim,
                "computeUnits": "all",
                "source": self.modelSource,
                "error": self.loadError ?? ""
            ])
        }
    }

    @objc func predict(_ call: CAPPluginCall) {
        guard let encoded = call.getString("features") else {
            call.reject("features (base64 float32) is required")
            return
        }
        let rows = call.getInt("rows") ?? 0
        guard rows > 0 else {
            call.reject("rows must be positive")
            return
        }
        guard let data = Data(base64Encoded: encoded) else {
            call.reject("features was not valid base64")
            return
        }
        guard data.count == rows * featureDim * MemoryLayout<Float32>.size else {
            call.reject("expected \(rows * featureDim) float32 values, got \(data.count) bytes")
            return
        }

        loadQueue.async {
            guard let model = self.ensureModel() else {
                call.reject(self.loadError ?? "model unavailable")
                return
            }

            let started = CFAbsoluteTimeGetCurrent()
            let input: [Float32] = data.withUnsafeBytes { raw in
                Array(raw.bindMemory(to: Float32.self))
            }

            do {
                var providers: [MLFeatureProvider] = []
                providers.reserveCapacity(rows)
                for row in 0..<rows {
                    let array = try MLMultiArray(shape: [NSNumber(value: self.featureDim)],
                                                 dataType: .float32)
                    let pointer = array.dataPointer.bindMemory(to: Float32.self,
                                                               capacity: self.featureDim)
                    for i in 0..<self.featureDim {
                        pointer[i] = input[row * self.featureDim + i]
                    }
                    providers.append(try MLDictionaryFeatureProvider(
                        dictionary: [self.inputName: MLFeatureValue(multiArray: array)]
                    ))
                }

                let batch = MLArrayBatchProvider(array: providers)
                let results = try model.predictions(fromBatch: batch)

                var output = [Float32](repeating: 0, count: rows * self.paramDim)
                for row in 0..<results.count {
                    guard let value = results.features(at: row).featureValue(for: self.outputName),
                          let array = value.multiArrayValue else {
                        call.reject("model returned no '\(self.outputName)' output")
                        return
                    }
                    let pointer = array.dataPointer.bindMemory(to: Float32.self,
                                                               capacity: self.paramDim)
                    for i in 0..<self.paramDim {
                        output[row * self.paramDim + i] = pointer[i]
                    }
                }

                let elapsed = (CFAbsoluteTimeGetCurrent() - started) * 1000
                let bytes = output.withUnsafeBufferPointer { Data(buffer: $0) }
                call.resolve([
                    "params": bytes.base64EncodedString(),
                    "rows": rows,
                    "ms": elapsed
                ])
            } catch {
                call.reject("inference failed: \(error.localizedDescription)")
            }
        }
    }
}
