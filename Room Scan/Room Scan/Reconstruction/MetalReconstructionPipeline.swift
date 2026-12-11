//
//  MetalReconstructionPipeline.swift
//  Room Scan
//
//  GPU compute wrapper for A16 Bionic Metal acceleration (bilateral depth filtering
//  and depth-to-world backprojection with normal estimation), with automatic CPU
//  fallback on Simulator or when Metal compute is unavailable.
//

import Foundation
import Metal
import simd

struct BackprojectedSurfacePoint {
    let position: SIMD3<Float>
    let normal: SIMD3<Float>
    let confidence: Float
}

final class MetalReconstructionPipeline {

    private struct DepthParamsGPU {
        var width: UInt32
        var height: UInt32
        var fx: Float
        var fy: Float
        var cx: Float
        var cy: Float
        var fullWidth: Float
        var fullHeight: Float
        var minDepth: Float
        var maxDepth: Float
        var minConfidence: Float
        var _pad: Float = 0
        var cameraToWorld: simd_float4x4
    }

    /// Exact 32-byte layout matching `BackprojectedPoint` in `ReconstructionShaders.metal`.
    private struct BackprojectedPointGPU {
        var positionAndConfidence: SIMD4<Float>
        var normalAndPad: SIMD4<Float>
    }

    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let bilateralPipeline: MTLComputePipelineState?
    private let backprojectPipeline: MTLComputePipelineState?

    var isGPUAvailable: Bool {
        bilateralPipeline != nil && backprojectPipeline != nil
    }

    init() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary() else {
            self.device = nil
            self.commandQueue = nil
            self.bilateralPipeline = nil
            self.backprojectPipeline = nil
            return
        }

        self.device = device
        self.commandQueue = queue
        self.bilateralPipeline = library.makeFunction(name: "bilateralFilterDepth")
            .flatMap { try? device.makeComputePipelineState(function: $0) }
        self.backprojectPipeline = library.makeFunction(name: "backprojectDepthToWorld")
            .flatMap { try? device.makeComputePipelineState(function: $0) }
    }

    /// Filters a depth map with an edge-preserving bilateral filter and backprojects
    /// valid pixels into world-space surface points with estimated normals.
    func filterAndBackproject(
        depths: [Float],
        confidence: [Float],
        width: Int,
        height: Int,
        keyframe: ReconstructionKeyframe,
        strideStep: Int = 2,
        minConfidence: Float = 0.30
    ) -> [BackprojectedSurfacePoint] {
        guard width > 2, height > 2,
              depths.count == width * height,
              confidence.count == width * height else {
            return []
        }

        if let gpuResult = runGPU(
            depths: depths,
            confidence: confidence,
            width: width,
            height: height,
            keyframe: keyframe,
            strideStep: strideStep,
            minConfidence: minConfidence
        ) {
            return gpuResult
        }

        return runCPUFallback(
            depths: depths,
            confidence: confidence,
            width: width,
            height: height,
            keyframe: keyframe,
            strideStep: strideStep,
            minConfidence: minConfidence
        )
    }

    // MARK: - GPU path

    private func runGPU(
        depths: [Float],
        confidence: [Float],
        width: Int,
        height: Int,
        keyframe: ReconstructionKeyframe,
        strideStep: Int,
        minConfidence: Float
    ) -> [BackprojectedSurfacePoint]? {
        guard let device,
              let commandQueue,
              let bilateralPipeline,
              let backprojectPipeline else {
            return nil
        }

        let count = width * height
        guard let inDepthBuf = device.makeBuffer(
            bytes: depths,
            length: count * MemoryLayout<Float>.stride,
            options: .storageModeShared
        ),
        let filteredDepthBuf = device.makeBuffer(
            length: count * MemoryLayout<Float>.stride,
            options: .storageModeShared
        ),
        let confBuf = device.makeBuffer(
            bytes: confidence,
            length: count * MemoryLayout<Float>.stride,
            options: .storageModeShared
        ),
        let outPointsBuf = device.makeBuffer(
            length: count * MemoryLayout<BackprojectedPointGPU>.stride,
            options: .storageModeShared
        ),
        let cmdBuffer = commandQueue.makeCommandBuffer() else {
            return nil
        }

        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let tgCount = MTLSize(
            width: (width + tgSize.width - 1) / tgSize.width,
            height: (height + tgSize.height - 1) / tgSize.height,
            depth: 1
        )

        // Pass 1: Bilateral filter
        if let encoder = cmdBuffer.makeComputeCommandEncoder() {
            var dims = SIMD2<UInt32>(UInt32(width), UInt32(height))
            encoder.setComputePipelineState(bilateralPipeline)
            encoder.setBuffer(inDepthBuf, offset: 0, index: 0)
            encoder.setBuffer(filteredDepthBuf, offset: 0, index: 1)
            encoder.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 2)
            encoder.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
            encoder.endEncoding()
        }

        // Pass 2: Backproject + normals
        if let encoder = cmdBuffer.makeComputeCommandEncoder() {
            var params = DepthParamsGPU(
                width: UInt32(width),
                height: UInt32(height),
                fx: keyframe.fx,
                fy: keyframe.fy,
                cx: keyframe.cx,
                cy: keyframe.cy,
                fullWidth: keyframe.fullWidth,
                fullHeight: keyframe.fullHeight,
                minDepth: 0.25,
                maxDepth: 6.5,
                minConfidence: minConfidence,
                cameraToWorld: keyframe.cameraToWorld
            )
            encoder.setComputePipelineState(backprojectPipeline)
            encoder.setBuffer(filteredDepthBuf, offset: 0, index: 0)
            encoder.setBuffer(confBuf, offset: 0, index: 1)
            encoder.setBuffer(outPointsBuf, offset: 0, index: 2)
            encoder.setBytes(&params, length: MemoryLayout<DepthParamsGPU>.size, index: 3)
            encoder.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
            encoder.endEncoding()
        }

        cmdBuffer.commit()
        cmdBuffer.waitUntilCompleted()

        // Fall back to CPU if the GPU command buffer errored
        guard cmdBuffer.status == .completed, cmdBuffer.error == nil else {
            return nil
        }

        let ptr = outPointsBuf.contents().assumingMemoryBound(to: BackprojectedPointGPU.self)
        var results: [BackprojectedSurfacePoint] = []
        results.reserveCapacity(count / max(strideStep * strideStep, 1))

        let step = max(1, strideStep)
        var y = 0
        while y < height {
            var x = 0
            while x < width {
                let p = ptr[y * width + x]
                let conf = p.positionAndConfidence.w
                if conf >= minConfidence {
                    results.append(BackprojectedSurfacePoint(
                        position: SIMD3<Float>(p.positionAndConfidence.x, p.positionAndConfidence.y, p.positionAndConfidence.z),
                        normal: SIMD3<Float>(p.normalAndPad.x, p.normalAndPad.y, p.normalAndPad.z),
                        confidence: conf
                    ))
                }
                x += step
            }
            y += step
        }
        return results
    }

    // MARK: - CPU fallback

    private func runCPUFallback(
        depths: [Float],
        confidence: [Float],
        width: Int,
        height: Int,
        keyframe: ReconstructionKeyframe,
        strideStep: Int,
        minConfidence: Float
    ) -> [BackprojectedSurfacePoint] {
        let sx = keyframe.fullWidth / Float(width)
        let sy = keyframe.fullHeight / Float(height)
        let step = max(1, strideStep)
        var results: [BackprojectedSurfacePoint] = []
        results.reserveCapacity((width * height) / (step * step))

        func backproject(_ x: Int, _ y: Int, _ d: Float) -> SIMD3<Float> {
            let u = (Float(x) + 0.5) * sx
            let v = (Float(y) + 0.5) * sy
            let cam = SIMD3<Float>(
                (u - keyframe.cx) * d / max(keyframe.fx, 1),
                (keyframe.cy - v) * d / max(keyframe.fy, 1),
                -d
            )
            return keyframe.cameraToWorld.apply(cam)
        }

        var y = 0
        while y < height - 1 {
            var x = 0
            while x < width - 1 {
                let idx = y * width + x
                let d = depths[idx]
                let conf = confidence[idx]
                if d >= 0.25 && d <= 6.5 && conf >= minConfidence {
                    let pC = backproject(x, y, d)
                    let dR = depths[idx + 1]
                    let dD = depths[idx + width]
                    var n = SIMD3<Float>(0, 1, 0)
                    if dR >= 0.25 && dD >= 0.25 {
                        let pR = backproject(x + 1, y, dR)
                        let pD = backproject(x, y + 1, dD)
                        let crossV = simd_cross(pD - pC, pR - pC)
                        let len = simd_length(crossV)
                        if len > 1e-5 { n = crossV / len }
                    }
                    results.append(BackprojectedSurfacePoint(
                        position: pC,
                        normal: n,
                        confidence: conf
                    ))
                }
                x += step
            }
            y += step
        }
        return results
    }
}
