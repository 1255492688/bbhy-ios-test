import SwiftUI
import CoreML
import Foundation

struct ContentView: View {
    @State private var lines: [String] = ["准备中…"]
    @State private var running = false
    @State private var didAutoRun = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Text("手机原生推理测速").font(.title2).bold()
                Text("16 次推理 · 模型 6AY 1210 · 输入 256×256").font(.footnote).foregroundColor(.secondary)
                Button(running ? "测速中…" : "再测一次") { run() }
                    .buttonStyle(.borderedProminent)
                    .disabled(running)
                ForEach(Array(lines.enumerated()), id: \.offset) { _, line in
                    Text(line)
                        .font(.system(size: 14, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding()
        }
        .onAppear {
            if !didAutoRun { didAutoRun = true; run() }
        }
    }

    func run() {
        if running { return }
        running = true
        lines = ["开始测速…"]
        DispatchQueue.global(qos: .userInitiated).async {
            let out = benchmark()
            DispatchQueue.main.async {
                lines = out
                running = false
            }
        }
    }
}

func benchmark() -> [String] {
    var log: [String] = []
    guard let url = Bundle.main.url(forResource: "Model", withExtension: "mlmodelc") else {
        return ["找不到模型文件 Model.mlmodelc", "Bundle: \(Bundle.main.bundlePath)"]
    }
    log.append("模型文件已找到")

    do {
        let arr = try MLMultiArray(shape: [1, 3, 256, 256], dataType: .float32)
        let n = arr.count
        let p = arr.dataPointer.bindMemory(to: Float32.self, capacity: n)
        var rng = SystemRandomNumberGenerator()
        for i in 0..<n { p[i] = Float.random(in: 0...1, using: &rng) }

        let runs: [(String, MLComputeUnits)] = [
            ("全部（含神经网络引擎）", .all),
            ("神经网络引擎+处理器", .cpuAndNeuralEngine),
            ("仅处理器", .cpuOnly)
        ]

        for (label, units) in runs {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = units
            let t0 = CFAbsoluteTimeGetCurrent()
            let model = try MLModel(contentsOf: url, configuration: cfg)
            let loadMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000

            var inputName: String? = model.modelDescription.inputDescriptionsByName.keys.first
            if inputName == nil {
                inputName = model.modelDescription.inputDescriptionsByName.keys.sorted().first
            }
            guard let name = inputName else {
                log.append("\(label): 读不到输入名")
                continue
            }
            let prov = try MLDictionaryFeatureProvider(dictionary: [name: MLFeatureValue(multiArray: arr)])

            _ = try model.prediction(from: prov)
            _ = try model.prediction(from: prov)

            var times: [Double] = []
            for _ in 0..<16 {
                let a = CFAbsoluteTimeGetCurrent()
                _ = try model.prediction(from: prov)
                times.append((CFAbsoluteTimeGetCurrent() - a) * 1000)
            }
            times.sort()
            let avg = times.reduce(0, +) / Double(times.count)
            log.append(String(format: "%@：平均 %.2f 毫秒，最快 %.2f，最慢 %.2f",
                              label, avg, times.first ?? 0, times.last ?? 0))
            log.append(String(format: "　加载模型 %.0f 毫秒，输入名 %@", loadMs, name))
        }
    } catch {
        log.append("出错：\(error.localizedDescription)")
    }
    return log
}
