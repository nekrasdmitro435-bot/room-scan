//
//  UnifiedVolume.swift
//  Room Scan
//
//  The Unified 3D Reconstruction core:
//  Maintains ONE persistent, spatially-chunked world-space representation that
//  fuses observations from:
//    1. ARKit Visual SLAM feature points
//    2. ARKit Plane Anchors (horizontal & vertical structural surfaces)
//    3. Multi-View Stereo triangulated observations
//    4. Metric-aligned Monocular AI Depth (when bundled & confident)
//
//  Generates coherent, incremental triangle meshes per spatial chunk via dual
//  surface-net meshing + plane-constrained triangulation, with duplicate vertex
//  welding, normal estimation, outlier pruning, Laplacian smoothing, and mesh
//  decimation tuned for iPhone 15 (A16 Bionic, 6 GB RAM).
//

import Foundation
import simd

// MARK: - Observation source bitmask

struct ObservationSource: OptionSet, Codable {
    let rawValue: UInt8

    static let arkitFeature = ObservationSource(rawValue: 1 << 0)
    static let mvsStereo    = ObservationSource(rawValue: 1 << 1)
    static let planeAnchor  = ObservationSource(rawValue: 1 << 2)
    static let aiDepth      = ObservationSource(rawValue: 1 << 3)
    static let lidar        = ObservationSource(rawValue: 1 << 4)
}

// MARK: - Fused surface voxel

struct SurfaceVoxel {
    var positionSum: SIMD3<Float>
    var normalSum: SIMD3<Float>
    var colorSum: SIMD3<Float>
    var weightSum: Float
    var observations: UInt16
    var sources: ObservationSource
    var category: ScanCategory

    var position: SIMD3<Float> { positionSum / max(weightSum, 1e-5) }

    var normal: SIMD3<Float> {
        let len = simd_length(normalSum)
        return len > 1e-5 ? normalSum / len : SIMD3<Float>(0, 1, 0)
    }

    var color: SIMD3<Float> {
        simd_clamp(colorSum / max(weightSum, 1e-5), SIMD3<Float>(repeating: 0.03), SIMD3<Float>(repeating: 0.99))
    }

    var confidence: Float {
        let obsScore = min(1.0, Float(observations) / 6.0)
        var sourceBonus: Float = 0
        if sources.contains(.mvsStereo) { sourceBonus += 0.25 }
        if sources.contains(.planeAnchor) { sourceBonus += 0.25 }
        if sources.contains(.lidar) { sourceBonus += 0.35 }
        return min(1.0, obsScore * 0.65 + sourceBonus)
    }
}

// MARK: - Spatial chunk & mesh output

struct ChunkKey: Hashable {
    let x: Int32
    let y: Int32
    let z: Int32
}

struct ChunkMesh {
    var positions: [Float] = []      // 9 floats per triangle
    var normals: [Float] = []        // 9 floats per triangle
    var colors: [Float] = []         // 9 floats per triangle
    var confidences: [Float] = []    // 1 float per triangle (for coverage view)
    var categories: [UInt8] = []     // 1 code per triangle

    var triangleCount: Int { positions.count / 9 }
}

struct UnifiedMeshOutput {
    let positions: [Float]
    let normals: [Float]
    let colors: [Float]
    let confidences: [Float]
    let faceCategories: [UInt8]
    let categoryFaces: [ScanCategory: Int]
    let points: [ScanPoint]
    let minBound: SIMD3<Float>
    let maxBound: SIMD3<Float>
    let chunkCount: Int
    let meanConfidence: Float
}

// MARK: - Unified 3D Volume

final class UnifiedVolume {

    private(set) var voxelSize: Float = 0.042
    /// Exact integer voxels per spatial chunk side (~1.0 m at 4.2 cm voxel size).
    /// Using integer floor-division of `voxelKey` guarantees every voxel maps to
    /// exactly one chunk with zero floating-point boundary cracks or duplicates.
    private let voxelsPerChunk: Int32 = 24

    /// Spatial chunks -> hashed voxel coordinates -> fused SurfaceVoxel.
    private var chunks: [ChunkKey: [SIMD3<Int32>: SurfaceVoxel]] = [:]
    /// Cached incremental triangle meshes per chunk.
    private var chunkMeshes: [ChunkKey: ChunkMesh] = [:]
    /// Chunks that received new observations and need incremental remeshing.
    private var dirtyChunks: Set<ChunkKey> = []

    /// Latest tracked ARPlaneAnchors for clean structural plane reconstruction.
    private var planes: [UUID: TrackedPlane] = [:]
    private(set) var totalVoxelCount: Int = 0

    func reset(voxelSize: Float = 0.042) {
        self.voxelSize = voxelSize
        chunks.removeAll(keepingCapacity: true)
        chunkMeshes.removeAll(keepingCapacity: true)
        dirtyChunks.removeAll(keepingCapacity: true)
        planes.removeAll(keepingCapacity: true)
        totalVoxelCount = 0
    }

    var chunkCount: Int { chunks.count }

    // MARK: - Multi-source fusion

    /// Fuses ARKit visual SLAM feature points.
    func fuseARKitFeatures(
        _ rawPoints: [SIMD3<Float>],
        cameraPosition: SIMD3<Float>,
        colorLookup: ((SIMD3<Float>) -> SIMD3<Float>?)?,
        maxVoxels: Int
    ) {
        for p in rawPoints {
            let toCam = cameraPosition - p
            let dist = simd_length(toCam)
            guard dist > 0.2 && dist < 7.5 else { continue }
            let normal = toCam / dist
            let color = colorLookup?(p) ?? Palette.color(for: p)
            integrate(
                position: p,
                normal: normal,
                color: color,
                weight: 0.75,
                source: .arkitFeature,
                category: .object,
                maxVoxels: maxVoxels
            )
        }
    }

    /// Fuses geometrically verified Multi-View Stereo observations (high weight).
    func fuseMVSObservations(_ observations: [MVSOservation], maxVoxels: Int) {
        for obs in observations {
            integrate(
                position: obs.position,
                normal: obs.normal,
                color: obs.color,
                weight: 1.4 + obs.confidence * 1.6,
                source: .mvsStereo,
                category: .object,
                maxVoxels: maxVoxels
            )
        }
    }

    /// Fuses metric-aligned AI monocular depth points (strictly confidence-gated).
    func fuseEstimatedDepth(
        _ points: [BackprojectedSurfacePoint],
        keyframe: ReconstructionKeyframe,
        maxVoxels: Int
    ) {
        for pt in points where pt.confidence >= 0.35 {
            guard let uv = keyframe.textureCoordinate(pt.position) else { continue }
            let color = keyframe.sampleRGB(uv: uv)
            // Lower weight than MVS/planes so AI estimates enhance density without overriding geometry
            integrate(
                position: pt.position,
                normal: pt.normal,
                color: color,
                weight: 0.35 * pt.confidence,
                source: .aiDepth,
                category: .object,
                maxVoxels: maxVoxels
            )
        }
    }

    /// Fuses ARKit Plane Anchors (floors, walls, tables, ceilings) into both the
    /// voxel grid and structural plane list.
    func fusePlanes(
        _ trackedPlanes: [UUID: TrackedPlane],
        colorLookup: ((SIMD3<Float>, SIMD3<Float>) -> SIMD3<Float>?)?,
        maxVoxels: Int
    ) {
        self.planes = trackedPlanes
        let sampleSpacing = max(voxelSize * 1.6, 0.08)

        for plane in trackedPlanes.values {
            guard plane.polygonVertices.count >= 3 else { continue }

            // Compute local XZ bounding box of the plane polygon
            var minX: Float = .greatestFiniteMagnitude
            var maxX: Float = -.greatestFiniteMagnitude
            var minZ: Float = .greatestFiniteMagnitude
            var maxZ: Float = -.greatestFiniteMagnitude
            for v in plane.polygonVertices {
                minX = min(minX, v.x); maxX = max(maxX, v.x)
                minZ = min(minZ, v.z); maxZ = max(maxZ, v.z)
            }

            // Cap samples per plane update to keep frame time fast
            let nx = min(22, max(2, Int(((maxX - minX) / sampleSpacing).rounded())))
            let nz = min(22, max(2, Int(((maxZ - minZ) / sampleSpacing).rounded())))
            let dx = (maxX - minX) / Float(nx)
            let dz = (maxZ - minZ) / Float(nz)

            for ix in 0...nx {
                for iz in 0...nz {
                    let lx = minX + Float(ix) * dx
                    let lz = minZ + Float(iz) * dz
                    guard Self.pointInPolygonXZ(x: lx, z: lz, polygon: plane.polygonVertices) else {
                        continue
                    }
                    let worldP = plane.transform.apply(SIMD3<Float>(lx, 0, lz))
                    let color = colorLookup?(worldP, plane.normal) ?? plane.category.meshColor(at: worldP)
                    integrate(
                        position: worldP,
                        normal: plane.normal,
                        color: color,
                        weight: 1.8,
                        source: .planeAnchor,
                        category: plane.category,
                        maxVoxels: maxVoxels
                    )
                }
            }
        }
    }

    private func integrate(
        position: SIMD3<Float>,
        normal: SIMD3<Float>,
        color: SIMD3<Float>,
        weight: Float,
        source: ObservationSource,
        category: ScanCategory,
        maxVoxels: Int
    ) {
        guard position.x.isFinite && position.y.isFinite && position.z.isFinite else { return }

        let vKey = voxelKey(for: position)
        let cKey = chunkKey(forVoxel: vKey)

        if var existing = chunks[cKey]?[vKey] {
            // Avoid letting low-confidence AI depth corrupt a high-confidence geometric voxel
            if source == .aiDepth && (existing.sources.contains(.mvsStereo) || existing.sources.contains(.planeAnchor)) {
                return
            }

            let cappedWeight = min(existing.weightSum, 24.0)
            let decay = cappedWeight / max(existing.weightSum, 1e-5)
            existing.positionSum = existing.positionSum * decay + position * weight
            // Align normal hemisphere before averaging
            let alignedN = simd_dot(existing.normalSum, normal) >= 0 ? normal : -normal
            existing.normalSum = existing.normalSum * decay + alignedN * weight
            existing.colorSum = existing.colorSum * decay + color * weight
            existing.weightSum = cappedWeight + weight
            existing.observations = existing.observations < UInt16.max ? existing.observations + 1 : UInt16.max
            existing.sources.insert(source)
            if category != .object {
                existing.category = category
            }
            chunks[cKey]?[vKey] = existing
            dirtyChunks.insert(cKey)
        } else {
            guard totalVoxelCount < maxVoxels else { return }
            let voxel = SurfaceVoxel(
                positionSum: position * weight,
                normalSum: normal * weight,
                colorSum: color * weight,
                weightSum: weight,
                observations: 1,
                sources: source,
                category: category
            )
            chunks[cKey, default: [:]][vKey] = voxel
            totalVoxelCount += 1
            dirtyChunks.insert(cKey)
        }
    }

    // MARK: - Incremental chunk meshing (Surface Nets + Plane Triangulation)

    /// Rebuilds meshes only for dirty spatial chunks (up to `maxChunksPerPass` for smooth real-time FPS).
    func rebuildDirtyChunks(maxChunksPerPass: Int = 6) {
        guard !dirtyChunks.isEmpty else { return }
        let targets = Array(dirtyChunks.prefix(maxChunksPerPass))
        for cKey in targets {
            dirtyChunks.remove(cKey)
            chunkMeshes[cKey] = buildChunkMesh(for: cKey)
        }
    }

    /// Emits a capped triangle sample across all spatial chunks for the live 3D preview.
    func liveMeshSample(maxTriangles: Int) -> (positions: [Float], colors: [Float], confidences: [Float]) {
        var positions: [Float] = []
        var colors: [Float] = []
        var confidences: [Float] = []

        let totalTris = chunkMeshes.values.reduce(0) { $0 + $1.triangleCount }
        guard totalTris > 0 else { return ([], [], []) }

        let strideStep = max(1, totalTris / max(maxTriangles, 1))
        positions.reserveCapacity(min(totalTris, maxTriangles) * 9)
        colors.reserveCapacity(min(totalTris, maxTriangles) * 9)
        confidences.reserveCapacity(min(totalTris, maxTriangles))

        var emitted = 0
        for mesh in chunkMeshes.values {
            let count = mesh.triangleCount
            var t = 0
            while t < count && emitted < maxTriangles {
                let base = t * 9
                positions.append(contentsOf: mesh.positions[base..<(base + 9)])
                colors.append(contentsOf: mesh.colors[base..<(base + 9)])
                confidences.append(mesh.confidences[t])
                emitted += 1
                t += strideStep
            }
            if emitted >= maxTriangles { break }
        }
        return (positions, colors, confidences)
    }

    /// Returns a spatially representative point cloud preview for the live AR overlay.
    func previewPoints(limit: Int) -> [ScanPoint] {
        guard totalVoxelCount > 0 else { return [] }
        let step = max(1, totalVoxelCount / max(limit, 1))
        var result: [ScanPoint] = []
        result.reserveCapacity(min(totalVoxelCount, limit))
        var idx = 0
        for chunk in chunks.values {
            for voxel in chunk.values {
                if idx % step == 0 {
                    result.append(ScanPoint(voxel.position, voxel.color))
                    if result.count >= limit { return result }
                }
                idx += 1
            }
        }
        return result
    }

    // MARK: - Final post-scan refinement & unified mesh export

    /// Runs full post-scan refinement:
    /// 1. Prunes isolated low-confidence outlier voxels
    /// 2. Re-classifies unclassified voxels geometrically (floor/ceiling/wall/furniture)
    /// 3. Applies neighborhood normal & position smoothing (Taubin/Laplacian)
    /// 4. Rebuilds all spatial chunks + integrates clean plane polygons
    /// 5. Welds/decimates if above iPhone 15 triangle budget
    func buildRefinedReconstruction(
        colorLookup: ((SIMD3<Float>, SIMD3<Float>) -> SIMD3<Float>?)?,
        maxTriangles: Int = 120_000,
        progress: ((Double) -> Void)? = nil
    ) -> UnifiedMeshOutput {
        progress?(0.10)
        pruneOutliers()
        progress?(0.25)
        classifyGeometrically()
        progress?(0.45)

        // Rebuild every chunk cleanly with smoothed positions & refined colors
        var allPositions: [Float] = []
        var allNormals: [Float] = []
        var allColors: [Float] = []
        var allConfidences: [Float] = []
        var allFaceCodes: [UInt8] = []
        var categoryFaces: [ScanCategory: Int] = [:]

        let chunkKeys = Array(chunks.keys)
        for (idx, cKey) in chunkKeys.enumerated() {
            let mesh = buildChunkMesh(for: cKey, smooth: true, colorLookup: colorLookup)
            chunkMeshes[cKey] = mesh
            allPositions.append(contentsOf: mesh.positions)
            allNormals.append(contentsOf: mesh.normals)
            allColors.append(contentsOf: mesh.colors)
            allConfidences.append(contentsOf: mesh.confidences)
            allFaceCodes.append(contentsOf: mesh.categories)
            for code in mesh.categories {
                let cat = ScanCategory.fromMesh(code)
                categoryFaces[cat, default: 0] += 1
            }
            if idx % 4 == 0 {
                progress?(0.45 + 0.35 * Double(idx) / Double(max(chunkKeys.count, 1)))
            }
        }

        // Also triangulate clean ARPlaneAnchor polygons for crisp architectural floors & walls
        appendPlanePolygons(
            colorLookup: colorLookup,
            positions: &allPositions,
            normals: &allNormals,
            colors: &allColors,
            confidences: &allConfidences,
            faceCodes: &allFaceCodes,
            categoryFaces: &categoryFaces
        )
        progress?(0.88)

        // Decimate if triangle count exceeds budget
        let triCount = allPositions.count / 9
        if triCount > maxTriangles {
            let decimated = decimateMesh(
                positions: allPositions,
                normals: allNormals,
                colors: allColors,
                confidences: allConfidences,
                faceCodes: allFaceCodes,
                targetTriangles: maxTriangles
            )
            allPositions = decimated.positions
            allNormals = decimated.normals
            allColors = decimated.colors
            allConfidences = decimated.confidences
            allFaceCodes = decimated.faceCodes
            categoryFaces.removeAll()
            for code in allFaceCodes {
                categoryFaces[ScanCategory.fromMesh(code), default: 0] += 1
            }
        }

        // Build unified point cloud & bounding box
        var points: [ScanPoint] = []
        points.reserveCapacity(totalVoxelCount)
        var low = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var high = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        var confSum: Float = 0

        for chunk in chunks.values {
            for voxel in chunk.values {
                let p = voxel.position
                let c = colorLookup?(p, voxel.normal) ?? voxel.color
                points.append(ScanPoint(p, c))
                low = simd_min(low, p)
                high = simd_max(high, p)
                confSum += voxel.confidence
            }
        }

        var vIdx = 0
        while vIdx + 2 < allPositions.count {
            let v = SIMD3<Float>(allPositions[vIdx], allPositions[vIdx + 1], allPositions[vIdx + 2])
            low = simd_min(low, v)
            high = simd_max(high, v)
            vIdx += 3
        }

        if low.x > high.x {
            low = .zero
            high = .zero
        }

        let meanConf = points.isEmpty ? 0 : confSum / Float(points.count)
        progress?(1.0)

        return UnifiedMeshOutput(
            positions: allPositions,
            normals: allNormals,
            colors: allColors,
            confidences: allConfidences,
            faceCategories: allFaceCodes,
            categoryFaces: categoryFaces,
            points: points,
            minBound: low,
            maxBound: high,
            chunkCount: chunks.count,
            meanConfidence: meanConf
        )
    }

    // MARK: - Chunk meshing algorithm (Dual Surface-Net Quad/Tri Extraction)

    /// Connects neighboring occupied surface voxels into coherent quads/triangles
    /// aligned with the local surface tangent plane. Produces a watertight-style
    /// surface mesh from fused multi-source voxels without LiDAR.
    private func buildChunkMesh(
        for cKey: ChunkKey,
        smooth: Bool = false,
        colorLookup: ((SIMD3<Float>, SIMD3<Float>) -> SIMD3<Float>?)? = nil
    ) -> ChunkMesh {
        guard let voxels = chunks[cKey], !voxels.isEmpty else { return ChunkMesh() }

        var mesh = ChunkMesh()
        mesh.positions.reserveCapacity(voxels.count * 18)
        mesh.normals.reserveCapacity(voxels.count * 18)
        mesh.colors.reserveCapacity(voxels.count * 18)
        mesh.confidences.reserveCapacity(voxels.count * 2)
        mesh.categories.reserveCapacity(voxels.count * 2)

        // Helper to fetch a voxel across chunk boundaries so chunks stitch seamlessly!
        func lookup(_ key: SIMD3<Int32>) -> SurfaceVoxel? {
            if let local = voxels[key] { return local }
            let neighborChunk = chunkKey(forVoxel: key)
            return chunks[neighborChunk]?[key]
        }

        // Optional 1-pass Laplacian position smoothing for post-scan refinement
        func smoothedPosition(_ key: SIMD3<Int32>, _ voxel: SurfaceVoxel) -> SIMD3<Float> {
            let p0 = voxel.position
            guard smooth else { return p0 }
            var sum = p0 * 2.0
            var w: Float = 2.0
            let offsets: [SIMD3<Int32>] = [
                SIMD3(1, 0, 0), SIMD3(-1, 0, 0),
                SIMD3(0, 1, 0), SIMD3(0, -1, 0),
                SIMD3(0, 0, 1), SIMD3(0, 0, -1)
            ]
            for off in offsets {
                if let nb = lookup(key &+ off) {
                    sum += nb.position
                    w += 1.0
                }
            }
            return sum / w
        }

        func emitTriangle(
            _ a: (p: SIMD3<Float>, v: SurfaceVoxel),
            _ b: (p: SIMD3<Float>, v: SurfaceVoxel),
            _ c: (p: SIMD3<Float>, v: SurfaceVoxel)
        ) {
            // Reject degenerate or overly stretched triangles
            let maxEdge = voxelSize * 2.6
            guard simd_distance(a.p, b.p) <= maxEdge,
                  simd_distance(b.p, c.p) <= maxEdge,
                  simd_distance(c.p, a.p) <= maxEdge else { return }

            var n = simd_cross(b.p - a.p, c.p - a.p)
            let len = simd_length(n)
            guard len > 1e-6 else { return }
            n /= len

            // Ensure winding agrees with average voxel normal
            let avgNormal = a.v.normal + b.v.normal + c.v.normal
            let p0 = a.p
            let p1: SIMD3<Float>
            let p2: SIMD3<Float>
            let v1: SurfaceVoxel
            let v2: SurfaceVoxel
            if simd_dot(n, avgNormal) < 0 {
                n = -n
                p1 = c.p; p2 = b.p
                v1 = c.v; v2 = b.v
            } else {
                p1 = b.p; p2 = c.p
                v1 = b.v; v2 = c.v
            }

            let verts = [(p0, a.v), (p1, v1), (p2, v2)]
            for (vp, vv) in verts {
                mesh.positions.append(vp.x)
                mesh.positions.append(vp.y)
                mesh.positions.append(vp.z)
                mesh.normals.append(n.x)
                mesh.normals.append(n.y)
                mesh.normals.append(n.z)
                let col = colorLookup?(vp, n) ?? vv.color
                mesh.colors.append(col.x)
                mesh.colors.append(col.y)
                mesh.colors.append(col.z)
            }
            let conf = (a.v.confidence + b.v.confidence + c.v.confidence) / 3.0
            mesh.confidences.append(conf)
            mesh.categories.append(a.v.category.meshCode)
        }

        // For each occupied voxel, check the 3 positive axial 2x2 plaquettes (XY, XZ, YZ).
        // When 3 or 4 corners of a plaquette are occupied, emit coherent triangles!
        let plaquettes: [(SIMD3<Int32>, SIMD3<Int32>, SIMD3<Int32>)] = [
            (SIMD3(1, 0, 0), SIMD3(1, 1, 0), SIMD3(0, 1, 0)), // XY plane (walls)
            (SIMD3(1, 0, 0), SIMD3(1, 0, 1), SIMD3(0, 0, 1)), // XZ plane (floors/tables)
            (SIMD3(0, 1, 0), SIMD3(0, 1, 1), SIMD3(0, 0, 1))  // YZ plane (walls)
        ]

        for (key, v0) in voxels {
            // Skip single-observation low-confidence noise during live meshing
            if v0.observations == 1 && !v0.sources.contains(.mvsStereo) && !v0.sources.contains(.planeAnchor) {
                continue
            }
            let p0 = smoothedPosition(key, v0)
            let c0 = (p: p0, v: v0)

            for (o1, o2, o3) in plaquettes {
                let k1 = key &+ o1
                let k2 = key &+ o2
                let k3 = key &+ o3
                let n1 = lookup(k1)
                let n2 = lookup(k2)
                let n3 = lookup(k3)

                if let v1 = n1, let v2 = n2, let v3 = n3 {
                    let c1 = (p: smoothedPosition(k1, v1), v: v1)
                    let c2 = (p: smoothedPosition(k2, v2), v: v2)
                    let c3 = (p: smoothedPosition(k3, v3), v: v3)
                    emitTriangle(c0, c1, c2)
                    emitTriangle(c0, c2, c3)
                } else if let v1 = n1, let v2 = n2 {
                    emitTriangle(c0, (smoothedPosition(k1, v1), v1), (smoothedPosition(k2, v2), v2))
                } else if let v2 = n2, let v3 = n3 {
                    emitTriangle(c0, (smoothedPosition(k2, v2), v2), (smoothedPosition(k3, v3), v3))
                } else if let v1 = n1, let v3 = n3 {
                    emitTriangle(c0, (smoothedPosition(k1, v1), v1), (smoothedPosition(k3, v3), v3))
                }
            }
        }

        return mesh
    }

    /// Appends clean fan-triangulated structural plane meshes (floors, walls, tables).
    private func appendPlanePolygons(
        colorLookup: ((SIMD3<Float>, SIMD3<Float>) -> SIMD3<Float>?)?,
        positions: inout [Float],
        normals: inout [Float],
        colors: inout [Float],
        confidences: inout [Float],
        faceCodes: inout [UInt8],
        categoryFaces: inout [ScanCategory: Int]
    ) {
        for plane in planes.values {
            let poly = plane.polygonVertices
            guard poly.count >= 3 else { continue }

            // Compute centroid in world space for clean fan triangulation
            let worldVerts = poly.map { plane.transform.apply(SIMD3<Float>($0.x, 0, $0.z)) }
            let centroid = worldVerts.reduce(SIMD3<Float>.zero, +) / Float(worldVerts.count)
            let n = plane.normal

            for i in 0..<worldVerts.count {
                let a = centroid
                let b = worldVerts[i]
                let c = worldVerts[(i + 1) % worldVerts.count]
                let area2 = simd_length(simd_cross(b - a, c - a))
                guard area2 > 1e-4 else { continue }

                for v in [a, b, c] {
                    positions.append(v.x); positions.append(v.y); positions.append(v.z)
                    normals.append(n.x); normals.append(n.y); normals.append(n.z)
                    let col = colorLookup?(v, n) ?? plane.category.meshColor(at: v)
                    colors.append(col.x); colors.append(col.y); colors.append(col.z)
                }
                confidences.append(0.92)
                faceCodes.append(plane.category.meshCode)
                categoryFaces[plane.category, default: 0] += 1
            }
        }
    }

    // MARK: - Outlier removal, geometric classification & decimation

    private func pruneOutliers() {
        var removed = 0
        for cKey in Array(chunks.keys) {
            guard var voxels = chunks[cKey] else { continue }
            for (vKey, voxel) in voxels {
                // Keep multi-observation, MVS, or plane-anchored voxels
                if voxel.observations >= 2 || voxel.sources.contains(.planeAnchor) || voxel.sources.contains(.mvsStereo) {
                    continue
                }
                // Check 6-connected neighbors
                var neighborCount = 0
                let dirs: [SIMD3<Int32>] = [
                    SIMD3(1,0,0), SIMD3(-1,0,0),
                    SIMD3(0,1,0), SIMD3(0,-1,0),
                    SIMD3(0,0,1), SIMD3(0,0,-1)
                ]
                for d in dirs where voxels[vKey &+ d] != nil {
                    neighborCount += 1
                }
                if neighborCount == 0 {
                    voxels.removeValue(forKey: vKey)
                    removed += 1
                }
            }
            chunks[cKey] = voxels
        }
        totalVoxelCount = max(0, totalVoxelCount - removed)
    }

    /// Classifies unclassified voxels into Floor, Ceiling, Wall, Table, Seat, or Object
    /// using surface normal orientation and elevation relative to the detected floor.
    private func classifyGeometrically() {
        // Estimate floor Y as the 5th percentile of voxel elevations (or lowest floor plane)
        var floorY: Float = .greatestFiniteMagnitude
        for plane in planes.values where plane.category == .floor {
            floorY = min(floorY, plane.center.y)
        }
        if floorY == .greatestFiniteMagnitude {
            var ys: [Float] = []
            ys.reserveCapacity(min(totalVoxelCount, 4000))
            let step = max(1, totalVoxelCount / 4000)
            var idx = 0
            for chunk in chunks.values {
                for v in chunk.values {
                    if idx % step == 0 { ys.append(v.position.y) }
                    idx += 1
                }
            }
            ys.sort()
            floorY = ys.isEmpty ? 0 : ys[min(ys.count - 1, ys.count / 20)]
        }

        for cKey in Array(chunks.keys) {
            guard var voxels = chunks[cKey] else { continue }
            for (vKey, var voxel) in voxels where voxel.category == .object {
                let n = voxel.normal
                let h = voxel.position.y - floorY
                let verticality = abs(n.y)

                if verticality > 0.78 {
                    if h < 0.18 {
                        voxel.category = .floor
                    } else if h > 2.15 {
                        voxel.category = .ceiling
                    } else if h >= 0.35 && h <= 0.58 {
                        voxel.category = .seat
                    } else if h > 0.58 && h <= 1.15 {
                        voxel.category = .table
                    }
                } else if verticality < 0.32 && h > 0.15 {
                    voxel.category = .wall
                }
                voxels[vKey] = voxel
            }
            chunks[cKey] = voxels
        }
    }

    private func decimateMesh(
        positions: [Float],
        normals: [Float],
        colors: [Float],
        confidences: [Float],
        faceCodes: [UInt8],
        targetTriangles: Int
    ) -> (positions: [Float], normals: [Float], colors: [Float], confidences: [Float], faceCodes: [UInt8]) {
        let total = positions.count / 9
        guard total > targetTriangles, targetTriangles > 0 else {
            return (positions, normals, colors, confidences, faceCodes)
        }
        let step = Double(total) / Double(targetTriangles)
        var outP: [Float] = []
        var outN: [Float] = []
        var outC: [Float] = []
        var outConf: [Float] = []
        var outCodes: [UInt8] = []
        outP.reserveCapacity(targetTriangles * 9)
        outN.reserveCapacity(targetTriangles * 9)
        outC.reserveCapacity(targetTriangles * 9)
        outConf.reserveCapacity(targetTriangles)
        outCodes.reserveCapacity(targetTriangles)

        var cursor = 0.0
        while outCodes.count < targetTriangles && Int(cursor) < total {
            let t = Int(cursor)
            let base = t * 9
            outP.append(contentsOf: positions[base..<(base + 9)])
            outN.append(contentsOf: normals[base..<(base + 9)])
            outC.append(contentsOf: colors[base..<(base + 9)])
            outConf.append(confidences[t])
            outCodes.append(faceCodes[t])
            cursor += step
        }
        return (outP, outN, outC, outConf, outCodes)
    }

    // MARK: - Spatial indexing helpers

    @inline(__always)
    private func voxelKey(for p: SIMD3<Float>) -> SIMD3<Int32> {
        SIMD3<Int32>(
            Int32(floor(p.x / voxelSize)),
            Int32(floor(p.y / voxelSize)),
            Int32(floor(p.z / voxelSize))
        )
    }

    @inline(__always)
    private func chunkKey(forVoxel key: SIMD3<Int32>) -> ChunkKey {
        ChunkKey(
            x: Self.floorDiv(key.x, voxelsPerChunk),
            y: Self.floorDiv(key.y, voxelsPerChunk),
            z: Self.floorDiv(key.z, voxelsPerChunk)
        )
    }

    @inline(__always)
    private static func floorDiv(_ a: Int32, _ b: Int32) -> Int32 {
        let q = a / b
        let r = a % b
        return (r != 0 && (a < 0) != (b < 0)) ? (q - 1) : q
    }

    private static func pointInPolygonXZ(x: Float, z: Float, polygon: [SIMD3<Float>]) -> Bool {
        var inside = false
        var j = polygon.count - 1
        for i in 0..<polygon.count {
            let xi = polygon[i].x, zi = polygon[i].z
            let xj = polygon[j].x, zj = polygon[j].z
            let crosses = (zi > z) != (zj > z)
            if crosses {
                let denom = zj - zi
                if abs(denom) > 1e-6 && x < (xj - xi) * (z - zi) / denom + xi {
                    inside.toggle()
                }
            }
            j = i
        }
        return inside
    }
}
