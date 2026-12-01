// Compile Metal kernels and print what the compiler decided per pipeline:
// maxTotalThreadsPerThreadgroup (drops as registers per thread grow), static threadgroup memory, SIMD width.
//   swift bench/pipeline_stats.swift file1.metal [file2.metal ...]    (each file: one kernel named "k")
import Foundation
import Metal

let dev = MTLCreateSystemDefaultDevice()!
print("device:", dev.name)
for path in CommandLine.arguments.dropFirst() {
    let src = try! String(contentsOfFile: path, encoding: .utf8)
    let opts = MTLCompileOptions()
    opts.mathMode = .fast
    do {
        let lib = try dev.makeLibrary(source: src, options: opts)
        let fn = lib.makeFunction(name: "k")!
        let t0 = Date()
        let pso = try dev.makeComputePipelineState(function: fn)
        let dt = Date().timeIntervalSince(t0)
        print(String(format: "%@: maxThreadsPerTG %d  staticTGmem %d B  simdWidth %d  compile %.1f s",
                     (path as NSString).lastPathComponent, pso.maxTotalThreadsPerThreadgroup,
                     pso.staticThreadgroupMemoryLength, pso.threadExecutionWidth, dt))
    } catch {
        print((path as NSString).lastPathComponent, "error:", error)
    }
}
