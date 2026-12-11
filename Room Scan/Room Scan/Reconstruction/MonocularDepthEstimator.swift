//
//  MonocularDepthEstimator.swift
//  Room Scan
//
//  Integrates lightweight Core ML monocular depth estimation (e.g. Depth Anything V2
//  Small FP16 or MiDaS Small) on the iPhone 15 A16 Bionic Neural Engine.
//
//  Crucial design principle:
//  Monocular AI depth is relative and scale-ambiguous. This module aligns raw AI
//  predictions to metric ARKit + MVS anchors via robust least-squares fitting,
//  applies temporal consistency checks against previous keyframes, and assigns
//  explicit per-pixel confidence so uncertain predictions never hallucinate geometry.
//
//  To enable Neural Engine monocular depth:
//  Add Apple's official `DepthAnythingV2SmallF16.mlpackage` (or `DepthAnythingSmall.mlpackage`)
//  to `Room Scan/Room Scan/Resources/`. When absent, the estimator honestly reports
//  `.modelNotBundled` and the hybrid pipeline operates on ARKit SLAM + Planes + MVS.
//

import ARKit
import CoreImage
import CoreML
import Foundation
import Vision
import simd

// MARK: - Depth estimator status

enum DepthModelStatus: Equatable {
    case ready(modelName: String)
    case modelNotBundled
    case failed(String)

    var label: String {
        switch self {
        case .ready(let name): return "AI Depth (\(name))"
        case .modelNotBundled: return "MVS + SLAM (no AI model bundled)"
        case .failed: return "AI Depth unavailable"
        }
    }

    var isAvailable: Bool {
        if case .ready = self { return true }
        return false
    }
}

// MARK: - Metric depth result

struct EstimatedDepthMap {
    let width: Int
    let height: Int
    let metricDepths: [Float]   // metres per pixel (0 = invalid/uncertain)
    let confidence: [Float]     // [0, 1] per pixel
    let scaleFitRMSE: Float     // alignment residual against ARKit/MVS anchors (metres)
    let anchorCount: Int
    let inferenceMs: Double
}

// MARK: - Monocular depth estimator

final class MonocularDepthEstimator {

    private(set) var status: DepthModelStatus = .modelNotBundled
    private var visionModel: VNCoreMLModel?
    private var lastInferenceTime: TimeInterval = 0

    /// Previous keyframe depth snapshot for temporal consistency checking.
    private var previousDepth: (
        width: Int,
        height: Int,
        depths: [Float],
        worldToCamera: simd_float4x4,
        fx: Float, fy: Float, cx: Float, cy: Float,
        fullWidth: Float, fullHeight: Float
    )?

    private static let candidateModelNames = [
        "DepthAnythingV2SmallF16",
        "DepthAnythingV2Small",
        "DepthAnythingSmallF16",
        "DepthAnythingSmall",
        "MiDaSSmall"
    ]

    init() {
        loadBundledModel()
    }

    func reset() {
        lastInferenceTime = 0
        previousDepth = nil
    }

    private func loadBundledModel() {
        let config = MLModelConfiguration()
        // Leverage A16 16-core Neural Engine + 5-core GPU + CPU fallback
        config.computeUnits = .all

        for name in Self.candidateModelNames {
            if let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") {
                do {
                    let mlModel = try MLModel(contentsOf: url, configuration: config)
                    visionModel = try VNCoreMLModel(for: mlModel)
                    status = .ready(modelName: name)
                    return
                } catch {
                    status = .failed(error.localizedDescription)
                    return
                }
            }
        }
        status = .modelNotBundled
    }

    /// Runs monocular depth inference on `pixelBuffer` if a Core ML model is bundled,
    /// aligns relative predictions to metric `anchors` (from ARKit feature points & MVS),
    /// and applies temporal consistency + gradient-edge uncertainty suppression.
    func estimateDepth(
        pixelBuffer: CVPixelBuffer,
        keyframe: ReconstructionKeyframe,
        metricAnchors: [SIMD3<Float>],
        tier: ReconstructionQualityTier,
        timestamp: TimeInterval
    ) -> EstimatedDepthMap? {
        guard let visionModel else { return nil }
        guard timestamp - lastInferenceTime >= tier.depthInferenceInterval else { return nil }
        guard metricAnchors.count >= 8 else { return nil }
        lastInferenceTime = timestamp

        let start = CFAbsoluteTimeGetCurrent()
        guard let rawMap = runInference(model: visionModel, pixelBuffer: pixelBuffer) else {
            return nil
        }
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0

        // Project metric 3D anchors into the raw depth map to fit metric scale & shift:
        // Depth Anything outputs relative inverse depth (disparity-like): 1/z ≈ a * d + b
        var samples: [(rel: Float, invMetric: Float)] = []
        samples.reserveCapacity(metricAnchors.count)

        for world in metricAnchors {
            guard let proj = keyframe.project(world),
                  proj.depth >= 0.35 && proj.depth <= 6.5,
                  proj.u >= 8, proj.v >= 8,
                  proj.u < keyframe.fullWidth - 8, proj.v < keyframe.fullHeight - 8 else {
                continue
            }
            let x = min(max(Int(proj.u / keyframe.fullWidth * Float(rawMap.width)), 0), rawMap.width - 1)
            let y = min(max(Int(proj.v / keyframe.fullHeight * Float(rawMap.height)), 0), rawMap.height - 1)
            let rel = rawMap.values[y * rawMap.width + x]
            guard rel.isFinite else { continue }
            samples.append((rel: rel, invMetric: 1.0 / proj.depth))
        }

        guard samples.count >= 6,
              let fit = Self.robustLinearFit(samples: samples),
              fit.scale > 1e-5 else {
            return nil
        }

        // Convert relative map to metric depth + compute confidence
        let w = rawMap.width
        let h = rawMap.height
        var depths = [Float](repeating: 0, count: w * h)
        var confidence = [Float](repeating: 0, count: w * h)

        // Base confidence drops when scale-fit RMSE is high
        let fitQuality = max(0, min(1.0, 1.0 - fit.rmse / 0.45))
        guard fitQuality > 0.25 else { return nil }

        for i in 0..<(w * h) {
            let invD = fit.scale * rawMap.values[i] + fit.shift
            guard invD > 0.14 && invD < 3.5 else { continue } // 0.28 m – 7.1 m
            let d = 1.0 / invD
            depths[i] = d
            // Depth accuracy degrades quadratically with distance
            let distConf = max(0.1, min(1.0, 1.0 - (d - 0.5) / 5.5))
            confidence[i] = fitQuality * distConf * 0.65 // AI depth capped below geometric MVS
        }

        // Suppress depth discontinuities (flying pixels at object silhouettes)
        suppressDepthEdges(depths: &depths, confidence: &confidence, width: w, height: h)

        // Apply temporal consistency check against previous keyframe's metric depth
        applyTemporalConsistency(
            depths: &depths,
            confidence: &confidence,
            width: w,
            height: h,
            keyframe: keyframe
        )

        previousDepth = (
            width: w,
            height: h,
            depths: depths,
            worldToCamera: keyframe.worldToCamera,
            fx: keyframe.fx,
            fy: keyframe.fy,
            cx: keyframe.cx,
            cy: keyframe.cy,
            fullWidth: keyframe.fullWidth,
            fullHeight: keyframe.fullHeight
        )

        return EstimatedDepthMap(
            width: w,
            height: h,
            metricDepths: depths,
            confidence: confidence,
            scaleFitRMSE: fit.rmse,
            anchorCount: samples.count,
            inferenceMs: elapsedMs
        )
    }

    // MARK: - Core ML inference

    private func runInference(
        model: VNCoreMLModel,
        pixelBuffer: CVPixelBuffer
    ) -> (width: Int, height: Int, values: [Float])? {
        var output: (width: Int, height: Int, values: [Float])?

        let request = VNCoreMLRequest(model: model) { req, _ in
            if let obs = req.results?.first as? VNCoreMLFeatureValueObservation,
               let array = obs.featureValue.multiArrayValue {
                output = Self.extractFloatArray(from: array)
            } else if let obs = req.results?.first as? VNPixelBufferObservation {
                output = Self.extractFloatBuffer(from: obs.pixelBuffer)
            }
        }
        request.imageCropAndScaleOption = .scaleFill

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return nil
        }
        return output
    }

    private static func extractFloatArray(from array: MLMultiArray) -> (Int, Int, [Float])? {
        let shape = array.shape.map(\.intValue)
        guard shape.count >= 2 else { return nil }
        let h = shape[shape.count - 2]
        let w = shape[shape.count - 1]
        guard w > 0, h > 0 else { return nil }

        var values = [Float](repeating: 0, count: w * h)
        let count = min(values.count, array.count)
        switch array.dataType {
        case .float32:
            let ptr = array.dataPointer.assumingMemoryBound(to: Float32.self)
            for i in 0..<count { values[i] = ptr[i] }
        case .float16:
            let ptr = array.dataPointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<count { values[i] = Self.halfToFloat(ptr[i]) }
        case .double:
            let ptr = array.dataPointer.assumingMemoryBound(to: Double.self)
            for i in 0..<count { values[i] = Float(ptr[i]) }
        default:
            return nil
        }
        return (w, h, values)
    }

    private static func extractFloatBuffer(from buffer: CVPixelBuffer) -> (Int, Int, [Float])? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let w = CVPixelBufferGetWidth(buffer)
        let h = CVPixelBufferGetHeight(buffer)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        let fmt = CVPixelBufferGetPixelFormatType(buffer)

        var values = [Float](repeating: 0, count: w * h)
        if fmt == kCVPixelFormatType_DepthFloat32 || fmt == kCVPixelFormatType_OneComponent32Float {
            for y in 0..<h {
                let row = base.advanced(by: y * stride).assumingMemoryBound(to: Float32.self)
                for x in 0..<w { values[y * w + x] = row[x] }
            }
            return (w, h, values)
        } else if fmt == kCVPixelFormatType_DepthFloat16 || fmt == kCVPixelFormatType_OneComponent16Half {
            for y in 0..<h {
                let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt16.self)
                for x in 0..<w { values[y * w + x] = Self.halfToFloat(row[x]) }
            }
            return (w, h, values)
        }
        return nil
    }

    /// Architecture-safe IEEE 754 binary16 -> Float32 conversion (compiles on both arm64 & x86_64 Simulator).
    private static func halfToFloat(_ bits: UInt16) -> Float {
        #if arch(arm64)
        return Float(Float16(bitPattern: bits))
        #else
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let frac = UInt32(bits & 0x03FF)
        if exp == 0 {
            return frac == 0 ? Float(bitPattern: sign) : Float(bitPattern: sign) + Float(frac) * pow(2.0, -24.0)
        } else if exp == 31 {
            return Float(bitPattern: sign | 0x7F800000 | (frac << 13))
        }
        let fExp = UInt32(exp + 112) << 23
        return Float(bitPattern: sign | fExp | (frac << 13))
        #endif
    }

    // MARK: - Robust least-squares metric scale & shift alignment

    static func robustLinearFit(
        samples: [(rel: Float, invMetric: Float)]
    ) -> (scale: Float, shift: Float, rmse: Float)? {
        guard samples.count >= 4 else { return nil }

        func fit(_ subset: [(rel: Float, invMetric: Float)]) -> (a: Float, b: Float)? {
            let n = Float(subset.count)
            guard n >= 2 else { return nil }
            var sx: Float = 0, sy: Float = 0, sxx: Float = 0, sxy: Float = 0
            for s in subset {
                sx += s.rel
                sy += s.invMetric
                sxx += s.rel * s.rel
                sxy += s.rel * s.invMetric
            }
            let denom = n * sxx - sx * sx
            guard abs(denom) > 1e-8 else { return nil }
            let a = (n * sxy - sx * sy) / denom
            let b = (sy - a * sx) / n
            return (a, b)
        }

        guard let initial = fit(samples) else { return nil }

        // Trim top 25% highest-residual outliers and refit (IRLS-style robustness)
        let scored = samples.map { s -> (sample: (rel: Float, invMetric: Float), err: Float) in
            let pred = initial.a * s.rel + initial.b
            return (s, abs(pred - s.invMetric))
        }.sorted { $0.err < $1.err }

        let keepCount = max(4, Int(Float(scored.count) * 0.75))
        let inliers = scored.prefix(keepCount).map(\.sample)
        guard let refined = fit(inliers) else { return nil }

        // Compute metric RMSE in metres across inliers
        var sqErr: Float = 0
        var valid = 0
        for s in inliers {
            let predInv = refined.a * s.rel + refined.b
            guard predInv > 0.05 && s.invMetric > 0.05 else { continue }
            let diff = (1.0 / predInv) - (1.0 / s.invMetric)
            sqErr += diff * diff
            valid += 1
        }
        guard valid >= 4 else { return nil }
        let rmse = sqrt(sqErr / Float(valid))
        return (refined.a, refined.b, rmse)
    }

    // MARK: - Edge suppression & temporal consistency

    private func suppressDepthEdges(
        depths: inout [Float],
        confidence: inout [Float],
        width: Int,
        height: Int
    ) {
        guard width >= 4, height >= 4 else { return }
        for y in 1..<(height - 1) {
            for x in 1..<(width - 1) {
                let idx = y * width + x
                let c = depths[idx]
                guard c > 0.1 else { continue }
                let gx = abs(depths[idx + 1] - depths[idx - 1])
                let gy = abs(depths[idx + width] - depths[idx - width])
                let grad = max(gx, gy) / max(c, 0.25)
                if grad > 0.18 {
                    confidence[idx] = 0
                    depths[idx] = 0
                }
            }
        }
    }

    private func applyTemporalConsistency(
        depths: inout [Float],
        confidence: inout [Float],
        width: Int,
        height: Int,
        keyframe: ReconstructionKeyframe
    ) {
        guard let prev = previousDepth else { return }
        let sx = keyframe.fullWidth / Float(width)
        let sy = keyframe.fullHeight / Float(height)

        for y in stride(from: 0, to: height, by: 2) {
            for x in stride(from: 0, to: width, by: 2) {
                let idx = y * width + x
                let d = depths[idx]
                guard d > 0.2, confidence[idx] > 0.1 else { continue }

                // Backproject to world space
                let u = (Float(x) + 0.5) * sx
                let v = (Float(y) + 0.5) * sy
                let camP = SIMD3<Float>(
                    (u - keyframe.cx) * d / max(keyframe.fx, 1),
                    (keyframe.cy - v) * d / max(keyframe.fy, 1),
                    -d
                )
                let worldP = keyframe.cameraToWorld.apply(camP)

                // Reproject into previous keyframe
                let prevCam = prev.worldToCamera.apply(worldP)
                let prevZ = -prevCam.z
                guard prevZ > 0.2 else { continue }
                let pu = prev.fx * prevCam.x / prevZ + prev.cx
                let pv = prev.cy - prev.fy * prevCam.y / prevZ
                guard pu >= 0, pv >= 0, pu < prev.fullWidth, pv < prev.fullHeight else { continue }

                let px = min(Int(pu / prev.fullWidth * Float(prev.width)), prev.width - 1)
                let py = min(Int(pv / prev.fullHeight * Float(prev.height)), prev.height - 1)
                let seenPrev = prev.depths[py * prev.width + px]
                guard seenPrev > 0.2 else { continue }

                let relDiff = abs(prevZ - seenPrev) / max(prevZ, 0.5)
                if relDiff < 0.08 {
                    // Temporally consistent — boost confidence slightly
                    confidence[idx] = min(0.78, confidence[idx] * 1.18)
                } else if relDiff > 0.22 {
                    // Inconsistent across frames — penalize strongly to prevent phantom geometry
                    confidence[idx] *= 0.25
                }
            }
        }
    }
}
