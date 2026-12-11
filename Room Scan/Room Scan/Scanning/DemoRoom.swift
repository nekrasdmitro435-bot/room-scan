//
//  DemoRoom.swift
//  Room Scan
//
//  A procedurally built room that stands in for the camera when ARKit cannot run,
//  so the whole scan → 3D flow can be tried on any device.
//

import Foundation
import simd

struct DemoRoom {

    static let shared = DemoRoom()
    static let revealDuration: TimeInterval = 7

    struct Surface {
        var origin: SIMD3<Float>
        var u: SIMD3<Float>
        var v: SIMD3<Float>
        var category: ScanCategory
    }

    let points: [ScanPoint]
    let distances: [Float]
    let preview: [ScanPoint]
    let meshPositions: [Float]
    let meshColors: [Float]
    let faceDistances: [Float]
    let faceCategories: [ScanCategory]
    let categoryFaces: [ScanCategory: Int]
    let bounds: Bounds3
    let maxRadius: Float

    var triangleCount: Int { meshPositions.count / 9 }

    // MARK: - Build

    private init() {
        let surfaces = Self.roomSurfaces()
        let step: Float = 0.075
        let sweep = SIMD3<Float>(0, 1.45, -0.9)

        var sampled: [(distance: Float, point: ScanPoint)] = []
        var positions: [Float] = []
        var colors: [Float] = []
        var faceDistance: [Float] = []
        var faceCategory: [ScanCategory] = []
        var faces: [ScanCategory: Int] = [:]

        for surface in surfaces {
            let uLength = simd_length(surface.u)
            let vLength = simd_length(surface.v)
            guard uLength > 0.02, vLength > 0.02 else { continue }

            let uSteps = max(1, Int((uLength / step).rounded()))
            let vSteps = max(1, Int((vLength / step).rounded()))

            for i in 0...uSteps {
                for j in 0...vSteps {
                    let s = Float(i) / Float(uSteps)
                    let t = Float(j) / Float(vSteps)
                    let grain = SIMD3<Float>(
                        sin(Float(i) * 12.9898 + Float(j) * 78.233) * 0.012,
                        sin(Float(i) * 39.346 + Float(j) * 11.135) * 0.007,
                        sin(Float(i) * 73.156 + Float(j) * 52.235) * 0.012
                    )
                    let position = surface.origin + surface.u * s + surface.v * t + grain
                    let color = Self.pointColor(position, category: surface.category)
                    let point = ScanPoint(position, color)
                    sampled.append((simd_length(position - sweep), point))
                }
            }

            // Two triangles per surface, flat coloured.
            let a = surface.origin
            let b = surface.origin + surface.u
            let c = surface.origin + surface.u + surface.v
            let d = surface.origin + surface.v
            for triangle in [(a, b, c), (a, c, d)] {
                let centroid = (triangle.0 + triangle.1 + triangle.2) / 3
                let color = surface.category.meshColor(at: centroid)
                for vertex in [triangle.0, triangle.1, triangle.2] {
                    positions.append(vertex.x)
                    positions.append(vertex.y)
                    positions.append(vertex.z)
                    colors.append(color.x)
                    colors.append(color.y)
                    colors.append(color.z)
                }
                faceDistance.append(simd_length(centroid - sweep))
                faceCategory.append(surface.category)
                faces[surface.category, default: 0] += 2
            }
        }

        sampled.sort { $0.distance < $1.distance }

        let ordered = sampled.map { $0.point }
        let sorted = sampled.map { $0.distance }

        var preview: [ScanPoint] = []
        var index = 0
        while index < ordered.count {
            preview.append(ordered[index])
            index += 4
        }

        self.points = ordered
        self.distances = sorted
        self.preview = preview
        self.meshPositions = positions
        self.meshColors = colors
        self.faceDistances = faceDistance
        self.faceCategories = faceCategory
        self.categoryFaces = faces
        self.bounds = Bounds3(points: ordered)
        self.maxRadius = sorted.last ?? 1
    }

    // MARK: - Reveal

    func revealedCount(radius: Float) -> Int {
        var low = 0
        var high = distances.count
        while low < high {
            let mid = (low + high) / 2
            if distances[mid] <= radius {
                low = mid + 1
            } else {
                high = mid
            }
        }
        return low
    }

    func previewPoints(upTo count: Int, limit: Int) -> [ScanPoint] {
        let end = min(count, points.count)
        guard end > 0 else { return [] }
        let step = max(1, end / max(limit, 1))
        var result: [ScanPoint] = []
        result.reserveCapacity(limit)
        var index = 0
        while index < end {
            result.append(points[index])
            index += step
        }
        return result
    }

    func snapshot(radius: Float, duration: TimeInterval) -> ScanSnapshot {
        let count = revealedCount(radius: radius)
        let captured = Array(points.prefix(count))

        var low = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var high = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for point in captured {
            low = simd_min(low, point.position)
            high = simd_max(high, point.position)
        }

        var positions: [Float] = []
        var colors: [Float] = []
        var faces: [ScanCategory: Int] = [:]
        var codes: [UInt8] = []

        let triangles = meshPositions.count / 9
        for triangle in 0..<triangles where triangle < faceDistances.count {
            if faceDistances[triangle] > radius { continue }
            let category = faceCategories[triangle]
            faces[category, default: 0] += 1
            codes.append(category.meshCode)
            for vertex in 0..<3 {
                let base = (triangle * 3 + vertex) * 3
                positions.append(meshPositions[base])
                positions.append(meshPositions[base + 1])
                positions.append(meshPositions[base + 2])
                colors.append(meshColors[base])
                colors.append(meshColors[base + 1])
                colors.append(meshColors[base + 2])

                let point = SIMD3<Float>(meshPositions[base], meshPositions[base + 1], meshPositions[base + 2])
                low = simd_min(low, point)
                high = simd_max(high, point)
            }
        }

        if low.x > high.x {
            low = .zero
            high = .zero
        }

        return ScanSnapshot(
            createdAt: Date(),
            mode: .preview,
            duration: duration,
            points: captured,
            meshPositions: positions,
            meshColors: colors,
            categoryFaces: faces,
            minBound: low,
            maxBound: high,
            faceCategories: codes
        )
    }

    // MARK: - Colour

    private static func pointColor(_ position: SIMD3<Float>, category: ScanCategory) -> SIMD3<Float> {
        let glow = Palette.color(for: position)
        let mixed = Palette.mix(category.tint, glow, 0.45) * 1.08
        return simd_clamp(mixed, SIMD3<Float>(repeating: 0.05), SIMD3<Float>(repeating: 1))
    }

    // MARK: - Geometry

    private static func roomSurfaces() -> [Surface] {
        var surfaces: [Surface] = []

        // Shell of the room: floor and four walls, open at the top.
        surfaces.append(Surface(origin: SIMD3<Float>(-2.1, 0, -1.7), u: SIMD3<Float>(4.2, 0, 0), v: SIMD3<Float>(0, 0, 3.4), category: .floor))
        surfaces.append(Surface(origin: SIMD3<Float>(-2.1, 0, -1.7), u: SIMD3<Float>(4.2, 0, 0), v: SIMD3<Float>(0, 2.6, 0), category: .wall))
        surfaces.append(Surface(origin: SIMD3<Float>(-2.1, 0, 1.7), u: SIMD3<Float>(4.2, 0, 0), v: SIMD3<Float>(0, 2.6, 0), category: .wall))
        surfaces.append(Surface(origin: SIMD3<Float>(-2.1, 0, -1.7), u: SIMD3<Float>(0, 0, 3.4), v: SIMD3<Float>(0, 2.6, 0), category: .wall))
        surfaces.append(Surface(origin: SIMD3<Float>(2.1, 0, -1.7), u: SIMD3<Float>(0, 0, 3.4), v: SIMD3<Float>(0, 2.6, 0), category: .wall))

        // An opening on the west wall and a doorway on the north wall.
        surfaces.append(Surface(origin: SIMD3<Float>(-2.07, 0.95, -0.85), u: SIMD3<Float>(0, 0, 1.6), v: SIMD3<Float>(0, 1.25, 0), category: .window))
        surfaces.append(Surface(origin: SIMD3<Float>(-0.45, 0, -1.67), u: SIMD3<Float>(0.9, 0, 0), v: SIMD3<Float>(0, 2.05, 0), category: .door))

        // A few pieces of furniture, each one a solid box.
        surfaces.append(contentsOf: box(center: SIMD3<Float>(-1.0, 0.24, -1.15), size: SIMD3<Float>(1.9, 0.48, 0.85), category: .seat))
        surfaces.append(contentsOf: box(center: SIMD3<Float>(-1.0, 0.72, -1.5), size: SIMD3<Float>(1.9, 1.44, 0.22), category: .seat))
        surfaces.append(contentsOf: box(center: SIMD3<Float>(0.3, 0.21, 0.1), size: SIMD3<Float>(1.2, 0.42, 0.7), category: .table))
        surfaces.append(contentsOf: box(center: SIMD3<Float>(-1.4, 0.22, 0.9), size: SIMD3<Float>(0.7, 0.44, 0.7), category: .seat))
        surfaces.append(contentsOf: box(center: SIMD3<Float>(1.8, 0.45, -1.25), size: SIMD3<Float>(0.55, 0.9, 0.95), category: .object))
        surfaces.append(contentsOf: box(center: SIMD3<Float>(1.83, 1.0, 0.9), size: SIMD3<Float>(0.35, 2.0, 0.9), category: .object))

        return surfaces
    }

    private static func box(center: SIMD3<Float>, size: SIMD3<Float>, category: ScanCategory) -> [Surface] {
        let half = size * 0.5
        let low = center - half
        let high = center + half

        let x = SIMD3<Float>(size.x, 0, 0)
        let y = SIMD3<Float>(0, size.y, 0)
        let z = SIMD3<Float>(0, 0, size.z)

        return [
            Surface(origin: SIMD3<Float>(low.x, high.y, low.z), u: x, v: z, category: category),
            Surface(origin: SIMD3<Float>(low.x, low.y, low.z), u: x, v: z, category: category),
            Surface(origin: SIMD3<Float>(low.x, low.y, low.z), u: x, v: y, category: category),
            Surface(origin: SIMD3<Float>(low.x, low.y, high.z), u: x, v: y, category: category),
            Surface(origin: SIMD3<Float>(low.x, low.y, low.z), u: z, v: y, category: category),
            Surface(origin: SIMD3<Float>(high.x, low.y, low.z), u: z, v: y, category: category)
        ]
    }
}
