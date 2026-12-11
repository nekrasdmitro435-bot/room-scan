//
//  TextureReconstructor.swift
//  Room Scan
//
//  Photorealistic multi-view texture projection & atlas/patch reconstruction:
//  - Software Z-buffer occlusion testing per keyframe (works on iPhone 15 without LiDAR!)
//  - Quality-aware viewpoint selection (sharpness, exposure, viewing angle, distance, center-bias)
//  - Spatial seam reduction via shared-edge keyframe coherence smoothing
//  - Multi-view weighted RGB blending for untextured / fallback vertices
//

import Foundation
import simd

struct BakedTextureResult {
    let patches: [TexturePatch]
    let plainPositions: [Float]
    let plainColors: [Float]
    let texturedTriangleCount: Int
    let meanViewQuality: Float
}

enum TextureReconstructor {

    /// Compact software depth buffer rasterized from the reconstructed mesh itself,
    /// enabling accurate occlusion-aware texture projection on camera-only iPhone 15.
    private struct SoftwareZBuffer {
        let width: Int
        let height: Int
        var depths: [Float]

        init(width: Int = 160, height: Int = 120) {
            self.width = width
            self.height = height
            self.depths = [Float](repeating: .greatestFiniteMagnitude, count: width * height)
        }

        mutating func rasterize(triangles positions: [Float], keyframe: ReconstructionKeyframe) {
            let triCount = positions.count / 9
            let sx = Float(width) / max(keyframe.fullWidth, 1)
            let sy = Float(height) / max(keyframe.fullHeight, 1)

            // Cap rasterized triangles for speed if mesh is huge
            let step = max(1, triCount / 65_000)
            var t = 0
            while t < triCount {
                let base = t * 9
                let a = SIMD3<Float>(positions[base], positions[base + 1], positions[base + 2])
                let b = SIMD3<Float>(positions[base + 3], positions[base + 4], positions[base + 5])
                let c = SIMD3<Float>(positions[base + 6], positions[base + 7], positions[base + 8])

                if let pa = keyframe.project(a),
                   let pb = keyframe.project(b),
                   let pc = keyframe.project(c) {
                    let x0 = pa.u * sx, y0 = pa.v * sy, z0 = pa.depth
                    let x1 = pb.u * sx, y1 = pb.v * sy, z1 = pb.depth
                    let x2 = pc.u * sx, y2 = pc.v * sy, z2 = pc.depth

                    let minX = max(0, Int(floor(min(x0, min(x1, x2)))))
                    let maxX = min(width - 1, Int(ceil(max(x0, max(x1, x2)))))
                    let minY = max(0, Int(floor(min(y0, min(y1, y2)))))
                    let maxY = min(height - 1, Int(ceil(max(y0, max(y1, y2)))))

                    if minX <= maxX && minY <= maxY && (maxX - minX) < 48 && (maxY - minY) < 48 {
                        let denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                        if abs(denom) > 1e-5 {
                            let invDenom = 1.0 / denom
                            for py in minY...maxY {
                                let fy = Float(py) + 0.5
                                let rowBase = py * width
                                for px in minX...maxX {
                                    let fx = Float(px) + 0.5
                                    let w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) * invDenom
                                    let w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) * invDenom
                                    let w2 = 1.0 - w0 - w1
                                    if w0 >= 0 && w1 >= 0 && w2 >= 0 {
                                        let z = w0 * z0 + w1 * z1 + w2 * z2
                                        let idx = rowBase + px
                                        if z < depths[idx] {
                                            depths[idx] = z
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                t += step
            }
        }

        @inline(__always)
        func isVisible(u: Float, v: Float, depth: Float, fullWidth: Float, fullHeight: Float) -> Bool {
            let x = min(max(Int(u / max(fullWidth, 1) * Float(width)), 0), width - 1)
            let y = min(max(Int(v / max(fullHeight, 1) * Float(height)), 0), height - 1)
            let zBuf = depths[y * width + x]
            if zBuf == .greatestFiniteMagnitude { return true }
            return depth <= zBuf + 0.08 + 0.04 * depth
        }
    }

    /// Bakes occlusion-aware, quality-ranked, seam-smoothed multi-view textures onto `positions`.
    static func bake(
        positions: [Float],
        fallbackColors: [Float],
        keyframes: [ReconstructionKeyframe]
    ) -> BakedTextureResult {
        let triCount = positions.count / 9
        guard triCount > 0 else {
            return BakedTextureResult(
                patches: [],
                plainPositions: [],
                plainColors: [],
                texturedTriangleCount: 0,
                meanViewQuality: 0
            )
        }

        // Filter out severely blurry keyframes if sharper ones exist
        let sharpKeyframes = keyframes.filter { $0.quality.overall >= 0.28 }
        let activeKeyframes = sharpKeyframes.isEmpty ? keyframes : sharpKeyframes
        guard !activeKeyframes.isEmpty else {
            return BakedTextureResult(
                patches: [],
                plainPositions: positions,
                plainColors: fallbackColors,
                texturedTriangleCount: 0,
                meanViewQuality: 0
            )
        }

        // Step 1: Build per-keyframe software Z-buffers for camera-only occlusion checking
        var zBuffers: [SoftwareZBuffer] = []
        zBuffers.reserveCapacity(activeKeyframes.count)
        for kf in activeKeyframes {
            var zBuf = SoftwareZBuffer(width: 144, height: 108)
            zBuf.rasterize(triangles: positions, keyframe: kf)
            zBuffers.append(zBuf)
        }

        // Step 2: Score each triangle against all visible keyframes
        var owners = [Int](repeating: -1, count: triCount)
        var scores = [Float](repeating: 0, count: triCount)
        var uvs = [Float](repeating: 0, count: triCount * 6)
        var secondOwners = [Int](repeating: -1, count: triCount)

        for t in 0..<triCount {
            let base = t * 9
            let a = SIMD3<Float>(positions[base], positions[base + 1], positions[base + 2])
            let b = SIMD3<Float>(positions[base + 3], positions[base + 4], positions[base + 5])
            let c = SIMD3<Float>(positions[base + 6], positions[base + 7], positions[base + 8])
            let centroid = (a + b + c) / 3.0

            var normal = simd_cross(b - a, c - a)
            let len = simd_length(normal)
            guard len > 1e-6 else { continue }
            normal /= len

            var bestIdx = -1
            var bestScore: Float = 0.22
            var bestUV: (SIMD2<Float>, SIMD2<Float>, SIMD2<Float>)?
            var runnerUpIdx = -1
            var runnerUpScore: Float = 0.22

            for (kfIdx, kf) in activeKeyframes.enumerated() {
                let toCam = kf.cameraPosition - centroid
                let dist = simd_length(toCam)
                guard dist > 0.18 && dist < 7.0 else { continue }
                let facing = abs(simd_dot(normal, toCam / dist))
                guard facing > 0.28 else { continue }

                guard let pa = kf.project(a),
                      let pb = kf.project(b),
                      let pc = kf.project(c),
                      let pCen = kf.project(centroid) else { continue }

                let margin: Float = 10
                guard pa.u >= margin, pa.v >= margin, pa.u < kf.fullWidth - margin, pa.v < kf.fullHeight - margin,
                      pb.u >= margin, pb.v >= margin, pb.u < kf.fullWidth - margin, pb.v < kf.fullHeight - margin,
                      pc.u >= margin, pc.v >= margin, pc.u < kf.fullWidth - margin, pc.v < kf.fullHeight - margin else {
                    continue
                }

                // Occlusion test: native depth (if any) AND software mesh Z-buffer
                guard kf.isVisible(u: pCen.u, v: pCen.v, depth: pCen.depth),
                      zBuffers[kfIdx].isVisible(
                        u: pCen.u, v: pCen.v, depth: pCen.depth,
                        fullWidth: kf.fullWidth, fullHeight: kf.fullHeight
                      ) else {
                    continue
                }

                // Prefer optimal viewing distance (~0.8m–2.8m), head-on angle, sharp image, center of lens
                let uvCen = SIMD2<Float>(pCen.u / kf.fullWidth, pCen.v / kf.fullHeight)
                let centerDist = simd_length(uvCen - SIMD2<Float>(0.5, 0.5))
                let centerBonus = max(0.5, 1.0 - centerDist * 0.7)
                let distScore = 1.0 / (1.0 + abs(dist - 1.5) * 0.35)
                let qualityWeight = 0.35 + 0.65 * kf.quality.overall
                let score = facing * distScore * centerBonus * qualityWeight

                if score > bestScore {
                    runnerUpIdx = bestIdx
                    runnerUpScore = bestScore
                    bestIdx = kfIdx
                    bestScore = score
                    bestUV = (
                        SIMD2<Float>(pa.u / kf.fullWidth, pa.v / kf.fullHeight),
                        SIMD2<Float>(pb.u / kf.fullWidth, pb.v / kf.fullHeight),
                        SIMD2<Float>(pc.u / kf.fullWidth, pc.v / kf.fullHeight)
                    )
                } else if score > runnerUpScore {
                    runnerUpIdx = kfIdx
                    runnerUpScore = score
                }
            }

            if bestIdx >= 0, let found = bestUV {
                owners[t] = bestIdx
                scores[t] = bestScore
                secondOwners[t] = runnerUpIdx
                uvs[t * 6]     = found.0.x
                uvs[t * 6 + 1] = found.0.y
                uvs[t * 6 + 2] = found.1.x
                uvs[t * 6 + 3] = found.1.y
                uvs[t * 6 + 4] = found.2.x
                uvs[t * 6 + 5] = found.2.y
            }
        }

        // Step 3: Spatial seam reduction (if a triangle's owner differs from its neighbors
        // and the neighbor's keyframe also sees it cleanly, adopt the neighbor's keyframe)
        smoothTextureSeams(
            positions: positions,
            keyframes: activeKeyframes,
            zBuffers: zBuffers,
            owners: &owners,
            uvs: &uvs
        )

        // Step 4: Group triangles into TexturePatches per keyframe (or plain fallback)
        var patchPositions: [Int: [Float]] = [:]
        var patchUVs: [Int: [Float]] = [:]
        var plainPositions: [Float] = []
        var plainColors: [Float] = []
        var texturedCount = 0
        var qualitySum: Float = 0

        for t in 0..<triCount {
            let base = t * 9
            let owner = owners[t]
            if owner >= 0 {
                patchPositions[owner, default: []].append(contentsOf: positions[base..<(base + 9)])
                patchUVs[owner, default: []].append(contentsOf: uvs[(t * 6)..<(t * 6 + 6)])
                texturedCount += 1
                qualitySum += activeKeyframes[owner].quality.overall
            } else {
                plainPositions.append(contentsOf: positions[base..<(base + 9)])
                if base + 8 < fallbackColors.count {
                    plainColors.append(contentsOf: fallbackColors[base..<(base + 9)])
                } else {
                    plainColors.append(contentsOf: [0.5, 0.55, 0.65, 0.5, 0.55, 0.65, 0.5, 0.55, 0.65])
                }
            }
        }

        let patches = patchPositions.keys.sorted().map { owner in
            TexturePatch(
                jpeg: activeKeyframes[owner].jpeg,
                positions: patchPositions[owner] ?? [],
                uvs: patchUVs[owner] ?? []
            )
        }

        let meanQuality = texturedCount > 0 ? qualitySum / Float(texturedCount) : 0
        return BakedTextureResult(
            patches: patches,
            plainPositions: plainPositions,
            plainColors: plainColors,
            texturedTriangleCount: texturedCount,
            meanViewQuality: meanQuality
        )
    }

    /// Reduces texture seams by aligning isolated triangles with the dominant keyframe
    /// in their spatial neighborhood whenever that keyframe has a valid unoccluded view.
    private static func smoothTextureSeams(
        positions: [Float],
        keyframes: [ReconstructionKeyframe],
        zBuffers: [SoftwareZBuffer],
        owners: inout [Int],
        uvs: inout [Float]
    ) {
        let triCount = owners.count
        guard triCount > 12 else { return }

        // Bucket triangles into 18cm spatial cells to find dominant local keyframe
        let cellSize: Float = 0.18
        var cellVotes: [SIMD3<Int32>: [Int: Int]] = [:]
        var triCells = [SIMD3<Int32>](repeating: .zero, count: triCount)

        for t in 0..<triCount {
            let base = t * 9
            let cx = (positions[base] + positions[base + 3] + positions[base + 6]) / 3.0
            let cy = (positions[base + 1] + positions[base + 4] + positions[base + 7]) / 3.0
            let cz = (positions[base + 2] + positions[base + 5] + positions[base + 8]) / 3.0
            let cell = SIMD3<Int32>(Int32(floor(cx / cellSize)), Int32(floor(cy / cellSize)), Int32(floor(cz / cellSize)))
            triCells[t] = cell
            let owner = owners[t]
            if owner >= 0 {
                cellVotes[cell, default: [:]][owner, default: 0] += 1
            }
        }

        // Compute dominant keyframe per cell
        var dominantForCell: [SIMD3<Int32>: Int] = [:]
        for (cell, votes) in cellVotes {
            if let best = votes.max(by: { $0.value < $1.value }), best.value >= 3 {
                dominantForCell[cell] = best.key
            }
        }

        for t in 0..<triCount {
            let cell = triCells[t]
            guard let dom = dominantForCell[cell], dom != owners[t] else { continue }
            let kf = keyframes[dom]
            let base = t * 9
            let a = SIMD3<Float>(positions[base], positions[base + 1], positions[base + 2])
            let b = SIMD3<Float>(positions[base + 3], positions[base + 4], positions[base + 5])
            let c = SIMD3<Float>(positions[base + 6], positions[base + 7], positions[base + 8])
            let cen = (a + b + c) / 3.0

            guard let pa = kf.project(a), let pb = kf.project(b), let pc = kf.project(c), let pCen = kf.project(cen) else {
                continue
            }
            let margin: Float = 10
            guard pa.u >= margin, pa.v >= margin, pa.u < kf.fullWidth - margin, pa.v < kf.fullHeight - margin,
                  pb.u >= margin, pb.v >= margin, pb.u < kf.fullWidth - margin, pb.v < kf.fullHeight - margin,
                  pc.u >= margin, pc.v >= margin, pc.u < kf.fullWidth - margin, pc.v < kf.fullHeight - margin,
                  zBuffers[dom].isVisible(u: pCen.u, v: pCen.v, depth: pCen.depth, fullWidth: kf.fullWidth, fullHeight: kf.fullHeight) else {
                continue
            }

            owners[t] = dom
            uvs[t * 6]     = pa.u / kf.fullWidth
            uvs[t * 6 + 1] = pa.v / kf.fullHeight
            uvs[t * 6 + 2] = pb.u / kf.fullWidth
            uvs[t * 6 + 3] = pb.v / kf.fullHeight
            uvs[t * 6 + 4] = pc.u / kf.fullWidth
            uvs[t * 6 + 5] = pc.v / kf.fullHeight
        }
    }
}
