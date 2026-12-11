//
//  MultiViewStereo.swift
//  Room Scan
//
//  Real Multi-View Stereo pipeline for camera-only iPhone 15 reconstruction:
//  - Grid-bucketed Harris/corner keypoint detection
//  - Rotation-steered 256-bit BRIEF binary descriptors
//  - Covisible keyframe matching with Lowe's ratio test & epipolar verification
//  - Two-view midpoint / DLT triangulation using known ARKit SLAM poses
//  - Cheirality, parallax angle, and reprojection error outlier rejection
//

import Foundation
import simd

// MARK: - Triangulated 3D observation

struct MVSOservation {
    let position: SIMD3<Float>
    let normal: SIMD3<Float>
    let color: SIMD3<Float>
    let confidence: Float       // [0, 1] from parallax + reprojection error
    let parallaxDegrees: Float
    let reprojectionErrorPx: Float
}

// MARK: - Keypoint + 256-bit binary descriptor

struct MVSKeypoint {
    let x: Float
    let y: Float
    let response: Float
    let angle: Float
    let d0: UInt64
    let d1: UInt64
    let d2: UInt64
    let d3: UInt64

    @inline(__always)
    func hammingDistance(to other: MVSKeypoint) -> Int {
        (d0 ^ other.d0).nonzeroBitCount
        + (d1 ^ other.d1).nonzeroBitCount
        + (d2 ^ other.d2).nonzeroBitCount
        + (d3 ^ other.d3).nonzeroBitCount
    }
}

// MARK: - Multi-View Stereo engine

final class MultiViewStereo {

    /// Cached extracted keypoints per keyframe ID (capped to avoid unbounded RAM).
    private var featureCache: [Int: [MVSKeypoint]] = [:]
    private var cacheOrder: [Int] = []
    private let maxCachedKeyframes = 40

    /// Deterministic 256-pair BRIEF sampling pattern within radius 9 px.
    private static let briefPattern: [(SIMD2<Float>, SIMD2<Float>)] = {
        var pairs: [(SIMD2<Float>, SIMD2<Float>)] = []
        pairs.reserveCapacity(256)
        var seed: UInt64 = 0x9E3779B97F4A7C15
        func nextFloat() -> Float {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            let val = Float((seed >> 33) & 0x7FFFFFFF) / Float(0x7FFFFFFF)
            return val * 2.0 - 1.0
        }
        for _ in 0..<256 {
            let p1 = SIMD2<Float>(nextFloat() * 8.5, nextFloat() * 8.5)
            let p2 = SIMD2<Float>(nextFloat() * 8.5, nextFloat() * 8.5)
            pairs.append((p1, p2))
        }
        return pairs
    }()

    func reset() {
        featureCache.removeAll(keepingCapacity: true)
        cacheOrder.removeAll(keepingCapacity: true)
    }

    /// Extracts features for `target`, matches against `neighbors`, and returns
    /// geometrically verified triangulated 3D surface observations.
    func reconstruct(
        target: ReconstructionKeyframe,
        neighbors: [ReconstructionKeyframe],
        featureBudget: Int
    ) -> [MVSOservation] {
        let targetFeatures = features(for: target, budget: featureBudget)
        guard !targetFeatures.isEmpty else { return [] }

        var observations: [MVSOservation] = []
        observations.reserveCapacity(targetFeatures.count)

        for neighbor in neighbors {
            let neighborFeatures = features(for: neighbor, budget: featureBudget)
            guard !neighborFeatures.isEmpty else { continue }

            let pairs = match(
                source: targetFeatures,
                destination: neighborFeatures,
                maxHamming: 54,
                ratioThreshold: 0.78
            )
            guard !pairs.isEmpty else { continue }

            for (kpA, kpB) in pairs {
                guard let obs = triangulate(
                    kpA: kpA,
                    kfA: target,
                    kpB: kpB,
                    kfB: neighbor
                ) else { continue }
                observations.append(obs)
            }
        }

        return observations
    }

    // MARK: - Feature extraction (grid-bucketed Shi-Tomasi / Harris + rotated BRIEF)

    func features(for keyframe: ReconstructionKeyframe, budget: Int) -> [MVSKeypoint] {
        if let cached = featureCache[keyframe.id] {
            return cached
        }
        let extracted = Self.extractFeatures(
            gray: keyframe.grayPixels,
            width: keyframe.grayWidth,
            height: keyframe.grayHeight,
            budget: budget
        )
        featureCache[keyframe.id] = extracted
        cacheOrder.append(keyframe.id)
        if cacheOrder.count > maxCachedKeyframes {
            let oldest = cacheOrder.removeFirst()
            featureCache.removeValue(forKey: oldest)
        }
        return extracted
    }

    static func extractFeatures(
        gray: [UInt8],
        width: Int,
        height: Int,
        budget: Int
    ) -> [MVSKeypoint] {
        let border = 12
        guard width > border * 2 + 4, height > border * 2 + 4, gray.count == width * height else {
            return []
        }

        // Compute horizontal/vertical gradients and corner response (Harris) on 2px grid
        let cols = 8
        let rows = 6
        let cellW = max(1, (width - border * 2) / cols)
        let cellH = max(1, (height - border * 2) / rows)
        let perCellLimit = max(3, budget / (cols * rows) + 1)

        var buckets = [[(x: Int, y: Int, score: Float, angle: Float)]](
            repeating: [],
            count: cols * rows
        )

        var y = border
        while y < height - border {
            var x = border
            while x < width - border {
                // 3x3 structure tensor approximation
                var sxx: Float = 0
                var syy: Float = 0
                var sxy: Float = 0
                var gxCenter: Float = 0
                var gyCenter: Float = 0

                for dy in -1...1 {
                    let rowBase = (y + dy) * width
                    for dx in -1...1 {
                        let idx = rowBase + (x + dx)
                        let gx = Float(Int(gray[idx + 1]) - Int(gray[idx - 1])) * 0.5
                        let gy = Float(Int(gray[idx + width]) - Int(gray[idx - width])) * 0.5
                        sxx += gx * gx
                        syy += gy * gy
                        sxy += gx * gy
                        if dx == 0 && dy == 0 {
                            gxCenter = gx
                            gyCenter = gy
                        }
                    }
                }

                let det = sxx * syy - sxy * sxy
                let trace = sxx + syy
                let harris = det - 0.04 * trace * trace

                if harris > 18_000 {
                    let bx = min((x - border) / cellW, cols - 1)
                    let by = min((y - border) / cellH, rows - 1)
                    let angle = atan2(gyCenter, gxCenter)
                    buckets[by * cols + bx].append((x, y, harris, angle))
                }
                x += 2
            }
            y += 2
        }

        // Non-maximum suppression within each spatial bucket for uniform room coverage
        var keypoints: [MVSKeypoint] = []
        keypoints.reserveCapacity(budget)

        for var bucket in buckets where !bucket.isEmpty {
            bucket.sort { $0.score > $1.score }
            var kept: [(x: Int, y: Int)] = []
            for cand in bucket {
                var tooClose = false
                for existing in kept {
                    let dx = cand.x - existing.x
                    let dy = cand.y - existing.y
                    if dx * dx + dy * dy < 36 { // >= 6 px separation
                        tooClose = true
                        break
                    }
                }
                if tooClose { continue }
                kept.append((cand.x, cand.y))

                let desc = computeBRIEF(
                    gray: gray,
                    width: width,
                    height: height,
                    cx: Float(cand.x),
                    cy: Float(cand.y),
                    angle: cand.angle
                )
                keypoints.append(MVSKeypoint(
                    x: Float(cand.x),
                    y: Float(cand.y),
                    response: cand.score,
                    angle: cand.angle,
                    d0: desc.0,
                    d1: desc.1,
                    d2: desc.2,
                    d3: desc.3
                ))

                if kept.count >= perCellLimit || keypoints.count >= budget { break }
            }
            if keypoints.count >= budget { break }
        }

        return keypoints
    }

    private static func computeBRIEF(
        gray: [UInt8],
        width: Int,
        height: Int,
        cx: Float,
        cy: Float,
        angle: Float
    ) -> (UInt64, UInt64, UInt64, UInt64) {
        let c = cos(angle)
        let s = sin(angle)
        var words: (UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0)

        @inline(__always)
        func sample(_ p: SIMD2<Float>) -> UInt8 {
            let rx = cx + p.x * c - p.y * s
            let ry = cy + p.x * s + p.y * c
            let ix = min(max(Int(rx.rounded()), 0), width - 1)
            let iy = min(max(Int(ry.rounded()), 0), height - 1)
            return gray[iy * width + ix]
        }

        for i in 0..<256 {
            let pair = briefPattern[i]
            if sample(pair.0) < sample(pair.1) {
                let bit = UInt64(1) << UInt64(i & 63)
                switch i >> 6 {
                case 0: words.0 |= bit
                case 1: words.1 |= bit
                case 2: words.2 |= bit
                default: words.3 |= bit
                }
            }
        }
        return words
    }

    // MARK: - Descriptor matching with Lowe's ratio test

    private func match(
        source: [MVSKeypoint],
        destination: [MVSKeypoint],
        maxHamming: Int,
        ratioThreshold: Float
    ) -> [(MVSKeypoint, MVSKeypoint)] {
        var matches: [(MVSKeypoint, MVSKeypoint)] = []
        matches.reserveCapacity(min(source.count, destination.count))

        for kpA in source {
            var bestDist = Int.max
            var secondDist = Int.max
            var bestIdx = -1

            for (idx, kpB) in destination.enumerated() {
                let d = kpA.hammingDistance(to: kpB)
                if d < bestDist {
                    secondDist = bestDist
                    bestDist = d
                    bestIdx = idx
                } else if d < secondDist {
                    secondDist = d
                }
            }

            guard bestIdx >= 0, bestDist <= maxHamming else { continue }
            if secondDist > 0 && Float(bestDist) < Float(secondDist) * ratioThreshold {
                matches.append((kpA, destination[bestIdx]))
            }
        }
        return matches
    }

    // MARK: - Two-view triangulation & geometric verification

    private func triangulate(
        kpA: MVSKeypoint,
        kfA: ReconstructionKeyframe,
        kpB: MVSKeypoint,
        kfB: ReconstructionKeyframe
    ) -> MVSOservation? {
        let kA = kfA.grayIntrinsics
        let kB = kfB.grayIntrinsics

        // Backproject pixels to unit rays in camera space (ARKit: +X right, +Y up, -Z forward)
        let dirCamA = simd_normalize(SIMD3<Float>(
            (kpA.x - kA.cx) / max(kA.fx, 1),
            (kA.cy - kpA.y) / max(kA.fy, 1),
            -1.0
        ))
        let dirCamB = simd_normalize(SIMD3<Float>(
            (kpB.x - kB.cx) / max(kB.fx, 1),
            (kB.cy - kpB.y) / max(kB.fy, 1),
            -1.0
        ))

        // Transform rays to world space
        let rotA = simd_float3x3(
            SIMD3<Float>(kfA.cameraToWorld.columns.0.x, kfA.cameraToWorld.columns.0.y, kfA.cameraToWorld.columns.0.z),
            SIMD3<Float>(kfA.cameraToWorld.columns.1.x, kfA.cameraToWorld.columns.1.y, kfA.cameraToWorld.columns.1.z),
            SIMD3<Float>(kfA.cameraToWorld.columns.2.x, kfA.cameraToWorld.columns.2.y, kfA.cameraToWorld.columns.2.z)
        )
        let rotB = simd_float3x3(
            SIMD3<Float>(kfB.cameraToWorld.columns.0.x, kfB.cameraToWorld.columns.0.y, kfB.cameraToWorld.columns.0.z),
            SIMD3<Float>(kfB.cameraToWorld.columns.1.x, kfB.cameraToWorld.columns.1.y, kfB.cameraToWorld.columns.1.z),
            SIMD3<Float>(kfB.cameraToWorld.columns.2.x, kfB.cameraToWorld.columns.2.y, kfB.cameraToWorld.columns.2.z)
        )

        let oA = kfA.cameraPosition
        let oB = kfB.cameraPosition
        let dA = simd_normalize(rotA * dirCamA)
        let dB = simd_normalize(rotB * dirCamB)

        // Check parallax angle between rays (reject near-parallel degenerate matches)
        let cosAngle = min(max(simd_dot(dA, dB), -1), 1)
        let parallaxRad = acos(cosAngle)
        let parallaxDeg = parallaxRad * 180.0 / .pi
        guard parallaxDeg >= 2.2 && parallaxDeg <= 72.0 else { return nil }

        // Closest-point midpoint triangulation between two 3D rays:
        // minimize || (oA + tA*dA) - (oB + tB*dB) ||^2
        let w0 = oA - oB
        let b = simd_dot(dA, dB)
        let d = simd_dot(dA, w0)
        let e = simd_dot(dB, w0)
        let denom = 1.0 - b * b
        guard abs(denom) > 1e-5 else { return nil }

        let tA = (b * e - d) / denom
        let tB = (e - b * d) / denom

        // Cheirality + practical indoor depth range (0.25 m to 7.5 m)
        guard tA > 0.25 && tA < 7.5 && tB > 0.25 && tB < 7.5 else { return nil }

        let pA = oA + dA * tA
        let pB = oB + dB * tB
        let raySeparation = simd_distance(pA, pB)
        // Epipolar consistency: rays must nearly intersect in 3D space
        guard raySeparation < 0.04 + 0.025 * min(tA, tB) else { return nil }

        let worldPoint = (pA + pB) * 0.5

        // Verify reprojection error in both keyframes (in grayscale pixel space)
        guard let projA = kfA.project(worldPoint), let projB = kfB.project(worldPoint) else {
            return nil
        }
        let sxA = Float(kfA.grayWidth) / max(kfA.fullWidth, 1)
        let syA = Float(kfA.grayHeight) / max(kfA.fullHeight, 1)
        let errA = hypot(projA.u * sxA - kpA.x, projA.v * syA - kpA.y)

        let sxB = Float(kfB.grayWidth) / max(kfB.fullWidth, 1)
        let syB = Float(kfB.grayHeight) / max(kfB.fullHeight, 1)
        let errB = hypot(projB.u * sxB - kpB.x, projB.v * syB - kpB.y)

        let meanErr = (errA + errB) * 0.5
        guard meanErr < 2.4 else { return nil }

        // Estimate view-aligned surface normal (pointing toward midpoint of observing cameras)
        let normal = simd_normalize(((oA - worldPoint) + (oB - worldPoint)) * 0.5)

        // Blend RGB colors from both sharp observations
        let uvA = SIMD2<Float>(projA.u / kfA.fullWidth, projA.v / kfA.fullHeight)
        let uvB = SIMD2<Float>(projB.u / kfB.fullWidth, projB.v / kfB.fullHeight)
        let color = (kfA.sampleRGB(uv: uvA) + kfB.sampleRGB(uv: uvB)) * 0.5

        // Confidence combines parallax strength and low reprojection error
        let parallaxScore = min(1.0, parallaxDeg / 18.0)
        let reprojScore = max(0, 1.0 - meanErr / 2.4)
        let confidence = min(1.0, max(0.2, parallaxScore * 0.55 + reprojScore * 0.45))

        return MVSOservation(
            position: worldPoint,
            normal: normal,
            color: color,
            confidence: confidence,
            parallaxDegrees: parallaxDeg,
            reprojectionErrorPx: meanErr
        )
    }
}
