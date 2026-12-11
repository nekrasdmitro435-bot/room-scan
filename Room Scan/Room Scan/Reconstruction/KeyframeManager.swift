//
//  KeyframeManager.swift
//  Room Scan
//
//  Selects spatially well-distributed, sharp, well-exposed camera keyframes
//  for Multi-View Stereo, Monocular Depth alignment, Texture Reconstruction,
//  and optional Gaussian Splatting capture export.
//

import ARKit
import Accelerate
import CoreImage
import Foundation
import UIKit
import simd

// MARK: - Keyframe quality metrics

struct ImageQualityScore: Codable {
    let sharpness: Float        // normalized Laplacian variance [0, 1]
    let exposure: Float         // closeness to balanced luminance [0, 1]
    let motionStability: Float  // inverse of camera angular/linear motion [0, 1]

    var overall: Float {
        sharpness * 0.50 + exposure * 0.20 + motionStability * 0.30
    }
}

// MARK: - Reconstruction keyframe

struct ReconstructionKeyframe {
    let id: Int
    let timestamp: TimeInterval

    // Compact grayscale image for fast MVS feature extraction & matching
    let grayWidth: Int
    let grayHeight: Int
    let grayPixels: [UInt8]

    // Compact RGB image for fast point coloring & multi-view blending
    let rgbWidth: Int
    let rgbHeight: Int
    let rgbPixels: [UInt8]

    // Full camera sensor dimensions & intrinsics
    let fullWidth: Float
    let fullHeight: Float
    let fx: Float
    let fy: Float
    let cx: Float
    let cy: Float

    // Optional depth map (from LiDAR if present, or metric-aligned AI depth)
    var depthWidth: Int
    var depthHeight: Int
    var depths: [Float]
    var depthConfidence: [Float]

    // World <-> Camera transforms (ARKit camera coordinates: +X right, +Y up, -Z forward)
    let cameraToWorld: simd_float4x4
    let worldToCamera: simd_float4x4
    let cameraPosition: SIMD3<Float>
    let viewAxis: SIMD3<Float>

    // Image quality score (used to prefer sharp views during texture projection)
    let quality: ImageQualityScore

    // Compressed texture photo for textured 3D export & viewing
    let jpeg: Data

    /// Projects a world point into full-resolution camera pixel coordinates + depth (metres).
    func project(_ world: SIMD3<Float>) -> (u: Float, v: Float, depth: Float)? {
        let p = worldToCamera.apply(world)
        let depth = -p.z
        guard depth > 0.12 else { return nil }
        let u = fx * p.x / depth + cx
        let v = cy - fy * p.y / depth
        return (u, v, depth)
    }

    /// Projects a world point into normalized [0, 1] texture coordinates (top-left origin).
    func textureCoordinate(_ world: SIMD3<Float>, margin: Float = 8) -> SIMD2<Float>? {
        guard let p = project(world) else { return nil }
        guard p.u >= margin, p.v >= margin,
              p.u < fullWidth - margin, p.v < fullHeight - margin else { return nil }
        return SIMD2<Float>(p.u / fullWidth, p.v / fullHeight)
    }

    /// Checks whether a world point is visible (not occluded behind a closer measured depth).
    func isVisible(u: Float, v: Float, depth: Float) -> Bool {
        guard depthWidth > 0, depthHeight > 0, depths.count == depthWidth * depthHeight else {
            return true
        }
        let dx = min(max(Int(u / fullWidth * Float(depthWidth)), 0), depthWidth - 1)
        let dy = min(max(Int(v / fullHeight * Float(depthHeight)), 0), depthHeight - 1)
        let idx = dy * depthWidth + dx
        let seen = depths[idx]
        guard seen > 0.05 else { return true }
        if !depthConfidence.isEmpty && depthConfidence[idx] < 0.35 {
            return true
        }
        return depth <= seen + 0.06 + 0.035 * depth
    }

    /// Samples bilinear RGB color [0, 1] at normalized UV coordinates.
    func sampleRGB(uv: SIMD2<Float>) -> SIMD3<Float> {
        let fxPos = min(max(uv.x * Float(rgbWidth - 1), 0), Float(rgbWidth - 1))
        let fyPos = min(max(uv.y * Float(rgbHeight - 1), 0), Float(rgbHeight - 1))
        let x0 = Int(fxPos)
        let y0 = Int(fyPos)
        let x1 = min(x0 + 1, rgbWidth - 1)
        let y1 = min(y0 + 1, rgbHeight - 1)
        let tx = fxPos - Float(x0)
        let ty = fyPos - Float(y0)

        func px(_ x: Int, _ y: Int) -> SIMD3<Float> {
            let idx = (y * rgbWidth + x) * 3
            return SIMD3<Float>(
                Float(rgbPixels[idx]),
                Float(rgbPixels[idx + 1]),
                Float(rgbPixels[idx + 2])
            ) / 255.0
        }

        let c00 = px(x0, y0)
        let c10 = px(x1, y0)
        let c01 = px(x0, y1)
        let c11 = px(x1, y1)
        let top = c00 * (1 - tx) + c10 * tx
        let bot = c01 * (1 - tx) + c11 * tx
        return top * (1 - ty) + bot * ty
    }

    /// Grayscale intrinsics scaled to the MVS gray resolution.
    var grayIntrinsics: (fx: Float, fy: Float, cx: Float, cy: Float) {
        let sx = Float(grayWidth) / max(fullWidth, 1)
        let sy = Float(grayHeight) / max(fullHeight, 1)
        return (fx * sx, fy * sy, cx * sx, cy * sy)
    }
}

// MARK: - Keyframe manager

final class KeyframeManager {

    private(set) var keyframes: [ReconstructionKeyframe] = []
    private var nextID: Int = 0
    private var lastKeyframeTransform: simd_float4x4?
    private var lastTimestamp: TimeInterval = 0
    private var adaptiveSpacingMultiplier: Float = 1.0

    private let minTurnCosine: Float = 0.935 // ~20.7 degrees
    private let minInterval: TimeInterval = 0.28
    private static let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    func reset() {
        keyframes.removeAll(keepingCapacity: true)
        nextID = 0
        lastKeyframeTransform = nil
        lastTimestamp = 0
        adaptiveSpacingMultiplier = 1.0
    }

    /// Evaluates whether the current ARFrame should become a keyframe based on
    /// parallax baseline, motion stability, and image sharpness/exposure quality.
    func consider(
        frame: ARFrame,
        pose: CameraPoseSample,
        tier: ReconstructionQualityTier
    ) -> ReconstructionKeyframe? {
        guard pose.quality.isReliableForFusion else { return nil }
        guard frame.timestamp - lastTimestamp >= minInterval else { return nil }

        // Reject frames with heavy motion blur unless we have zero keyframes yet
        if !keyframes.isEmpty && (pose.linearSpeed > 1.6 || pose.angularSpeed > 1.8) {
            return nil
        }

        let transform = frame.camera.transform
        if let last = lastKeyframeTransform {
            let lastPos = SIMD3<Float>(last.columns.3.x, last.columns.3.y, last.columns.3.z)
            let lastFwd = simd_normalize(-SIMD3<Float>(last.columns.2.x, last.columns.2.y, last.columns.2.z))
            let dist = simd_distance(pose.position, lastPos)
            let dotFwd = simd_dot(pose.forward, lastFwd)
            let requiredSpacing = tier.keyframeSpacing * adaptiveSpacingMultiplier
            guard dist >= requiredSpacing || dotFwd < minTurnCosine else { return nil }
        }

        guard let kf = Self.extractKeyframe(
            id: nextID,
            frame: frame,
            pose: pose,
            grayTargetWidth: 320,
            rgbTargetWidth: 320,
            textureWidth: tier.textureWidth
        ) else { return nil }

        // Reject very blurry or badly clipped frames if we already have coverage
        if !keyframes.isEmpty && kf.quality.overall < 0.22 {
            return nil
        }

        nextID += 1
        if keyframes.count >= tier.maxKeyframes {
            thinLowestValueKeyframe()
        }

        keyframes.append(kf)
        lastKeyframeTransform = transform
        lastTimestamp = frame.timestamp
        return kf
    }

    /// Attaches or upgrades a keyframe's depth map (e.g. from metric-aligned AI depth).
    func attachDepth(
        toKeyframeID id: Int,
        width: Int,
        height: Int,
        depths: [Float],
        confidence: [Float]
    ) {
        guard let idx = keyframes.firstIndex(where: { $0.id == id }) else { return }
        // Never overwrite native LiDAR depth with estimated AI depth
        guard keyframes[idx].depthWidth == 0 else { return }
        keyframes[idx].depthWidth = width
        keyframes[idx].depthHeight = height
        keyframes[idx].depths = depths
        keyframes[idx].depthConfidence = confidence
    }

    /// Returns up to `count` spatially covisible neighbor keyframes with good stereo baseline.
    func covisibleNeighbors(
        for target: ReconstructionKeyframe,
        maxCount: Int = 3
    ) -> [ReconstructionKeyframe] {
        var candidates: [(kf: ReconstructionKeyframe, score: Float)] = []
        for kf in keyframes where kf.id != target.id {
            let baseline = simd_distance(kf.cameraPosition, target.cameraPosition)
            // Require meaningful stereo baseline (8 cm – 2.8 m) for reliable triangulation
            guard baseline >= 0.08 && baseline <= 2.8 else { continue }
            let viewOverlap = simd_dot(kf.viewAxis, target.viewAxis)
            guard viewOverlap > 0.35 else { continue }

            // Prefer moderate baseline (~0.25–0.85 m) and high overlap + sharpness
            let baselineScore = 1.0 - min(abs(baseline - 0.45) / 1.5, 1.0)
            let score = viewOverlap * 0.50 + baselineScore * 0.35 + kf.quality.sharpness * 0.15
            candidates.append((kf, score))
        }
        candidates.sort { $0.score > $1.score }
        return Array(candidates.prefix(maxCount).map(\.kf))
    }

    /// Samples the best camera RGB color for a 3D world point across sharp keyframes.
    func bestColor(at position: SIMD3<Float>, normal: SIMD3<Float>? = nil) -> SIMD3<Float>? {
        var bestColor: SIMD3<Float>?
        var bestScore: Float = 0.25

        for kf in keyframes {
            let toPoint = position - kf.cameraPosition
            let dist = simd_length(toPoint)
            guard dist > 0.15 && dist < 7.5 else { continue }
            let viewDir = toPoint / dist
            let inFrustum = simd_dot(viewDir, kf.viewAxis)
            guard inFrustum > 0.55 else { continue }

            var facing: Float = inFrustum
            if let n = normal {
                let nDot = abs(simd_dot(n, -viewDir))
                guard nDot > 0.25 else { continue }
                facing = nDot * 0.7 + inFrustum * 0.3
            }

            let distWeight = 1.0 / (1.0 + dist * 0.35)
            let score = facing * distWeight * (0.45 + 0.55 * kf.quality.overall)
            guard score > bestScore else { continue }

            guard let p = kf.project(position),
                  p.u >= 8, p.v >= 8, p.u < kf.fullWidth - 8, p.v < kf.fullHeight - 8,
                  kf.isVisible(u: p.u, v: p.v, depth: p.depth) else { continue }

            let uv = SIMD2<Float>(p.u / kf.fullWidth, p.v / kf.fullHeight)
            bestScore = score
            bestColor = kf.sampleRGB(uv: uv)
        }
        return bestColor
    }

    // MARK: - Memory-aware thinning

    /// Removes the most redundant / lowest-quality keyframe while preserving spatial coverage.
    private func thinLowestValueKeyframe() {
        guard keyframes.count >= 4 else { return }
        var worstIndex = 1
        var worstValue: Float = .greatestFiniteMagnitude

        // Keep first and most recent keyframes
        for i in 1..<(keyframes.count - 1) {
            let kf = keyframes[i]
            var nearestDist: Float = .greatestFiniteMagnitude
            for j in 0..<keyframes.count where j != i {
                let d = simd_distance(kf.cameraPosition, keyframes[j].cameraPosition)
                if d < nearestDist { nearestDist = d }
            }
            // Value = spatial uniqueness * image quality
            let value = nearestDist * (0.4 + 0.6 * kf.quality.overall)
            if value < worstValue {
                worstValue = value
                worstIndex = i
            }
        }
        keyframes.remove(at: worstIndex)
        adaptiveSpacingMultiplier = min(adaptiveSpacingMultiplier * 1.12, 2.5)
    }

    // MARK: - Image extraction & quality scoring

    private static func extractKeyframe(
        id: Int,
        frame: ARFrame,
        pose: CameraPoseSample,
        grayTargetWidth: Int,
        rgbTargetWidth: Int,
        textureWidth: Int
    ) -> ReconstructionKeyframe? {
        let buffer = frame.capturedImage

        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        guard CVPixelBufferGetPlaneCount(buffer) >= 2,
              let yBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
              let cBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else {
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
            return nil
        }

        let fullWidth = CVPixelBufferGetWidthOfPlane(buffer, 0)
        let fullHeight = CVPixelBufferGetHeightOfPlane(buffer, 0)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let cStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)

        let step = max(1, fullWidth / grayTargetWidth)
        let w = fullWidth / step
        let h = fullHeight / step

        let fullRange = CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        let lumaScale: Float = fullRange ? 1 : 255 / 219
        let chromaScale: Float = fullRange ? 1 : 255 / 224
        let yPlane = yBase.assumingMemoryBound(to: UInt8.self)
        let cPlane = cBase.assumingMemoryBound(to: UInt8.self)

        var gray = [UInt8](repeating: 0, count: w * h)
        var rgb = [UInt8](repeating: 0, count: w * h * 3)

        for row in 0..<h {
            let y = row * step
            let yRowOffset = y * yStride
            let cRowOffset = (y / 2) * cStride
            for col in 0..<w {
                let x = col * step
                let rawY = yPlane[yRowOffset + x]
                let gIdx = row * w + col
                gray[gIdx] = rawY

                let luma = (Float(rawY) - (fullRange ? 0 : 16)) * lumaScale
                let chromaIdx = cRowOffset + (x / 2) * 2
                let cb = (Float(cPlane[chromaIdx]) - 128) * chromaScale
                let cr = (Float(cPlane[chromaIdx + 1]) - 128) * chromaScale

                let out = gIdx * 3
                rgb[out] = clampByte(luma + 1.402 * cr)
                rgb[out + 1] = clampByte(luma - 0.344136 * cb - 0.714136 * cr)
                rgb[out + 2] = clampByte(luma + 1.772 * cb)
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, .readOnly)

        // Evaluate image quality (sharpness via Laplacian variance + exposure + motion)
        let quality = evaluateQuality(
            gray: gray,
            width: w,
            height: h,
            linearSpeed: pose.linearSpeed,
            angularSpeed: pose.angularSpeed
        )

        // Encode compressed JPEG for textured reconstruction
        guard let jpeg = encodeTextureJPEG(from: buffer, targetWidth: textureWidth) else {
            return nil
        }

        // Extract native LiDAR depth if available (empty on iPhone 15)
        let depth = extractDepth(from: frame.sceneDepth?.depthMap)
        let k = frame.camera.intrinsics

        return ReconstructionKeyframe(
            id: id,
            timestamp: frame.timestamp,
            grayWidth: w,
            grayHeight: h,
            grayPixels: gray,
            rgbWidth: w,
            rgbHeight: h,
            rgbPixels: rgb,
            fullWidth: Float(fullWidth),
            fullHeight: Float(fullHeight),
            fx: k[0][0],
            fy: k[1][1],
            cx: k[2][0],
            cy: k[2][1],
            depthWidth: depth.width,
            depthHeight: depth.height,
            depths: depth.values,
            depthConfidence: depth.values.isEmpty ? [] : [Float](repeating: 1.0, count: depth.values.count),
            cameraToWorld: frame.camera.transform,
            worldToCamera: simd_inverse(frame.camera.transform),
            cameraPosition: pose.position,
            viewAxis: pose.forward,
            quality: quality,
            jpeg: jpeg
        )
    }

    /// Computes sharpness (Laplacian variance), exposure balance, and motion stability.
    static func evaluateQuality(
        gray: [UInt8],
        width: Int,
        height: Int,
        linearSpeed: Float,
        angularSpeed: Float
    ) -> ImageQualityScore {
        guard width >= 8, height >= 8, gray.count == width * height else {
            return ImageQualityScore(sharpness: 0.5, exposure: 0.5, motionStability: 0.5)
        }

        // Sample interior pixels (stride 2) for fast Laplacian variance & mean luma
        var sumLap: Float = 0
        var sumLapSq: Float = 0
        var sumLuma: Float = 0
        var clippedCount = 0
        var samples = 0

        var y = 2
        while y < height - 2 {
            var x = 2
            while x < width - 2 {
                let idx = y * width + x
                let c = Float(gray[idx])
                let lap = -4.0 * c
                    + Float(gray[idx - 1])
                    + Float(gray[idx + 1])
                    + Float(gray[idx - width])
                    + Float(gray[idx + width])
                sumLap += lap
                sumLapSq += lap * lap
                sumLuma += c
                if rawIsClipped(gray[idx]) { clippedCount += 1 }
                samples += 1
                x += 2
            }
            y += 2
        }

        let n = Float(max(samples, 1))
        let meanLap = sumLap / n
        let variance = max(0, (sumLapSq / n) - (meanLap * meanLap))
        // Typical indoor sharp frames at 320px have Laplacian variance ~150–900; blurry < 40
        let sharpness = min(max(variance / 420.0, 0), 1)

        let meanLuma = (sumLuma / n) / 255.0
        let clippedFraction = Float(clippedCount) / n
        let lumaBalance = max(0, 1.0 - abs(meanLuma - 0.5) * 2.1)
        let exposure = max(0, lumaBalance * (1.0 - clippedFraction * 1.4))

        let motionPenalty = min(1.0, linearSpeed * 0.45 + angularSpeed * 0.35)
        let motionStability = max(0, 1.0 - motionPenalty)

        return ImageQualityScore(
            sharpness: sharpness,
            exposure: exposure,
            motionStability: motionStability
        )
    }

    private static func rawIsClipped(_ value: UInt8) -> Bool {
        value < 10 || value > 246
    }

    private static func clampByte(_ value: Float) -> UInt8 {
        UInt8(min(max(value, 0), 255))
    }

    private static func encodeTextureJPEG(from buffer: CVPixelBuffer, targetWidth: Int) -> Data? {
        let image = CIImage(cvPixelBuffer: buffer)
        let scale = min(1, CGFloat(targetWidth) / max(image.extent.width, 1))
        let scaled = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        guard let cg = ciContext.createCGImage(scaled, from: scaled.extent) else { return nil }
        return UIImage(cgImage: cg).jpegData(compressionQuality: 0.76)
    }

    private static func extractDepth(from buffer: CVPixelBuffer?) -> (width: Int, height: Int, values: [Float]) {
        guard let buffer,
              CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_DepthFloat32 else {
            return (0, 0, [])
        }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return (0, 0, []) }
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        var values = [Float](repeating: 0, count: width * height)
        for row in 0..<height {
            let line = base.advanced(by: row * stride).assumingMemoryBound(to: Float32.self)
            for col in 0..<width {
                values[row * width + col] = line[col]
            }
        }
        return (width, height, values)
    }
}
