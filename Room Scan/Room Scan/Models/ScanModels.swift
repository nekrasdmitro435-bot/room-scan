//
//  ScanModels.swift
//  Room Scan
//
//  The data a scan produces: coloured surface points and a triangle mesh.
//

import Foundation
import SwiftUI
import simd

// MARK: - Capture mode

enum ScanMode: String, Equatable, Codable {
    case lidar
    case hybridCamera
    case depth
    case preview

    var title: String {
        switch self {
        case .lidar: "LiDAR mesh"
        case .hybridCamera: "Hybrid 3D"
        case .depth: "Point cloud"
        case .preview: "Preview scan"
        }
    }

    var detail: String {
        switch self {
        case .lidar: "LiDAR scene reconstruction"
        case .hybridCamera: "ARKit SLAM · MVS · Camera"
        case .depth: "Feature point cloud"
        case .preview: "Simulated capture"
        }
    }
}

// MARK: - Surface classification

enum ScanCategory: String, CaseIterable, Hashable, Codable {
    case floor
    case wall
    case ceiling
    case table
    case seat
    case window
    case door
    case object

    var title: String {
        switch self {
        case .floor: "Floor"
        case .wall: "Wall"
        case .ceiling: "Ceiling"
        case .table: "Table"
        case .seat: "Seat"
        case .window: "Window"
        case .door: "Door"
        case .object: "Object"
        }
    }

    var tint: SIMD3<Float> {
        switch self {
        case .floor: return SIMD3<Float>(0.16, 0.66, 0.74)
        case .wall: return SIMD3<Float>(0.34, 0.50, 0.92)
        case .ceiling: return SIMD3<Float>(0.42, 0.40, 0.78)
        case .table: return SIMD3<Float>(1.00, 0.68, 0.32)
        case .seat: return SIMD3<Float>(0.58, 0.44, 1.00)
        case .window: return SIMD3<Float>(0.24, 0.86, 0.98)
        case .door: return SIMD3<Float>(0.40, 0.80, 0.62)
        case .object: return SIMD3<Float>(0.72, 0.76, 0.88)
        }
    }

    var color: Color {
        Color(red: Double(tint.x), green: Double(tint.y), blue: Double(tint.z))
    }

    /// Colour of one mesh face, gently shaded by how high it sits in the room.
    func meshColor(at position: SIMD3<Float>) -> SIMD3<Float> {
        let height = min(max(position.y / 2.6, 0), 1)
        let lift: Float = 0.55 + 0.45 * height
        let grain = 0.92 + 0.08 * (0.5 + 0.5 * sin(position.x * 3.1 + position.z * 2.7))
        let shaded = tint * lift * grain
        return simd_clamp(shaded, SIMD3<Float>(repeating: 0.04), SIMD3<Float>(repeating: 0.96))
    }

    /// Maps the raw value of ARKit's `ARMeshClassification`.
    static func fromMesh(_ raw: UInt8) -> ScanCategory {
        switch raw {
        case 1: return .wall
        case 2: return .floor
        case 3: return .ceiling
        case 4: return .table
        case 5: return .seat
        case 6: return .window
        case 7: return .door
        default: return .object
        }
    }

    /// This category's value in ARKit's `ARMeshClassification`, or 0 when unknown.
    var meshCode: UInt8 {
        switch self {
        case .wall: return 1
        case .floor: return 2
        case .ceiling: return 3
        case .table: return 4
        case .seat: return 5
        case .window: return 6
        case .door: return 7
        case .object: return 0
        }
    }

    /// A category from an ARKit classification code, or nil when there is none.
    static func fromMeshCode(_ code: UInt8) -> ScanCategory? {
        guard code > 0 else { return nil }
        return fromMesh(code)
    }
}

// MARK: - Points

struct ScanPoint: Codable {
    var x: Float
    var y: Float
    var z: Float
    var r: Float
    var g: Float
    var b: Float

    init(_ position: SIMD3<Float>, _ color: SIMD3<Float>) {
        x = position.x
        y = position.y
        z = position.z
        r = color.x
        g = color.y
        b = color.z
    }

    var position: SIMD3<Float> { SIMD3<Float>(x, y, z) }
    var color: SIMD3<Float> { SIMD3<Float>(r, g, b) }
}

// MARK: - Bounds

struct Bounds3 {
    var min: SIMD3<Float>
    var max: SIMD3<Float>

    init(min: SIMD3<Float>, max: SIMD3<Float>) {
        self.min = min
        self.max = max
    }

    init(points: [ScanPoint]) {
        var low = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var high = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for point in points {
            low = simd_min(low, point.position)
            high = simd_max(high, point.position)
        }
        if low.x > high.x {
            low = .zero
            high = .zero
        }
        self.min = low
        self.max = high
    }

    var extent: SIMD3<Float> { max - min }
    var center: SIMD3<Float> { (min + max) * 0.5 }
    var diagonal: Float { simd_length(extent) }
    var largest: Float { Swift.max(extent.x, Swift.max(extent.y, extent.z)) }

    func union(_ other: Bounds3) -> Bounds3 {
        Bounds3(min: simd_min(min, other.min), max: simd_max(max, other.max))
    }
}

// MARK: - Palette

enum Palette {
    static let low = SIMD3<Float>(0.52, 0.34, 0.98)
    static let mid = SIMD3<Float>(0.16, 0.78, 0.98)
    static let high = SIMD3<Float>(0.34, 0.96, 0.74)

    static func color(for position: SIMD3<Float>) -> SIMD3<Float> {
        let height = clamp((position.y + 0.1) / 2.5)
        let reach = clamp(simd_length(SIMD2<Float>(position.x, position.z)) / 4.5)
        var color = mix(low, mid, reach)
        color = mix(color, high, height * 0.5)
        let grain: Float = 0.90 + 0.10 * (0.5 + 0.5 * sin(position.x * 6.7 + position.z * 4.3 + position.y * 2.9))
        return color * grain
    }

    static func mix(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ amount: Float) -> SIMD3<Float> {
        let t = clamp(amount)
        return a + (b - a) * t
    }

    static func clamp(_ value: Float) -> Float {
        Swift.min(Swift.max(value, 0), 1)
    }
}

// MARK: - Snapshot

struct ScanSnapshot: Identifiable, Codable {
    let id = UUID()
    let createdAt: Date
    let mode: ScanMode
    let duration: TimeInterval
    let points: [ScanPoint]
    let meshPositions: [Float]
    let meshColors: [Float]
    let categoryFaces: [ScanCategory: Int]
    let minBound: SIMD3<Float>
    let maxBound: SIMD3<Float>
    /// ARKit's or geometric classification code for each mesh triangle (0 when unknown).
    var faceCategories: [UInt8] = []
    /// Per-triangle geometric confidence [0, 1] for coverage heatmap visualization.
    var faceConfidences: [Float] = []
    var texturePatches: [TexturePatch] = []
    var plainPositions: [Float] = []
    var plainColors: [Float] = []
    var keyframeCount: Int = 0
    var chunkCount: Int = 0
    var meanConfidence: Float = 0
    var mvsPointCount: Int = 0
    var aiDepthUsed: Bool = false

    var pointCount: Int { points.count }
    var triangleCount: Int { meshPositions.count / 9 }
    var hasMesh: Bool { triangleCount > 0 }
    var hasPoints: Bool { !points.isEmpty }
    var hasTextures: Bool { !texturePatches.isEmpty }

    var bounds: Bounds3 { Bounds3(min: minBound, max: maxBound) }
    var extent: SIMD3<Float> { maxBound - minBound }
    var center: SIMD3<Float> { (minBound + maxBound) * 0.5 }

    var sizeLabel: String {
        String(format: "%.1f × %.1f × %.1f m", extent.x, extent.y, extent.z)
    }

    var capturedLabel: String {
        createdAt.formatted(date: .abbreviated, time: .shortened)
    }

    var categories: [ScanCategory] {
        categoryFaces
            .filter { $0.value > 8 }
            .keys
            .sorted { $0.title < $1.title }
    }

    // MARK: - Codable

    enum CodingKeys: String, CodingKey {
        case createdAt, mode, duration, points, meshPositions, meshColors
        case categoryFaces, minBound, maxBound, faceCategories, faceConfidences
        case texturePatches, plainPositions, plainColors
        case keyframeCount, chunkCount, meanConfidence, mvsPointCount, aiDepthUsed
    }

    init(
        createdAt: Date,
        mode: ScanMode,
        duration: TimeInterval,
        points: [ScanPoint],
        meshPositions: [Float],
        meshColors: [Float],
        categoryFaces: [ScanCategory: Int],
        minBound: SIMD3<Float>,
        maxBound: SIMD3<Float>,
        faceCategories: [UInt8] = [],
        faceConfidences: [Float] = [],
        texturePatches: [TexturePatch] = [],
        plainPositions: [Float] = [],
        plainColors: [Float] = [],
        keyframeCount: Int = 0,
        chunkCount: Int = 0,
        meanConfidence: Float = 0,
        mvsPointCount: Int = 0,
        aiDepthUsed: Bool = false
    ) {
        self.createdAt = createdAt
        self.mode = mode
        self.duration = duration
        self.points = points
        self.meshPositions = meshPositions
        self.meshColors = meshColors
        self.categoryFaces = categoryFaces
        self.minBound = minBound
        self.maxBound = maxBound
        self.faceCategories = faceCategories
        self.faceConfidences = faceConfidences
        self.texturePatches = texturePatches
        self.plainPositions = plainPositions
        self.plainColors = plainColors
        self.keyframeCount = keyframeCount
        self.chunkCount = chunkCount
        self.meanConfidence = meanConfidence
        self.mvsPointCount = mvsPointCount
        self.aiDepthUsed = aiDepthUsed
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        createdAt = try container.decode(Date.self, forKey: .createdAt)
        mode = try container.decode(ScanMode.self, forKey: .mode)
        duration = try container.decode(TimeInterval.self, forKey: .duration)
        points = try container.decode([ScanPoint].self, forKey: .points)
        meshPositions = try container.decode([Float].self, forKey: .meshPositions)
        meshColors = try container.decode([Float].self, forKey: .meshColors)

        let faces = try container.decode([String: Int].self, forKey: .categoryFaces)
        var decoded: [ScanCategory: Int] = [:]
        for (key, value) in faces {
            if let category = ScanCategory(rawValue: key) { decoded[category] = value }
        }
        categoryFaces = decoded

        let low = try container.decode([Float].self, forKey: .minBound)
        let high = try container.decode([Float].self, forKey: .maxBound)
        minBound = SIMD3<Float>(
            low.count == 3 ? low[0] : 0,
            low.count == 3 ? low[1] : 0,
            low.count == 3 ? low[2] : 0
        )
        maxBound = SIMD3<Float>(
            high.count == 3 ? high[0] : 0,
            high.count == 3 ? high[1] : 0,
            high.count == 3 ? high[2] : 0
        )
        faceCategories = try container.decodeIfPresent([Int].self, forKey: .faceCategories)?.map { UInt8($0) } ?? []
        faceConfidences = try container.decodeIfPresent([Float].self, forKey: .faceConfidences) ?? []
        texturePatches = try container.decodeIfPresent([TexturePatch].self, forKey: .texturePatches) ?? []
        plainPositions = try container.decodeIfPresent([Float].self, forKey: .plainPositions) ?? []
        plainColors = try container.decodeIfPresent([Float].self, forKey: .plainColors) ?? []
        keyframeCount = try container.decodeIfPresent(Int.self, forKey: .keyframeCount) ?? 0
        chunkCount = try container.decodeIfPresent(Int.self, forKey: .chunkCount) ?? 0
        meanConfidence = try container.decodeIfPresent(Float.self, forKey: .meanConfidence) ?? 0
        mvsPointCount = try container.decodeIfPresent(Int.self, forKey: .mvsPointCount) ?? 0
        aiDepthUsed = try container.decodeIfPresent(Bool.self, forKey: .aiDepthUsed) ?? false
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(createdAt, forKey: .createdAt)
        try container.encode(mode, forKey: .mode)
        try container.encode(duration, forKey: .duration)
        try container.encode(points, forKey: .points)
        try container.encode(meshPositions, forKey: .meshPositions)
        try container.encode(meshColors, forKey: .meshColors)

        var faces: [String: Int] = [:]
        for (key, value) in categoryFaces { faces[key.rawValue] = value }
        try container.encode(faces, forKey: .categoryFaces)

        try container.encode([minBound.x, minBound.y, minBound.z], forKey: .minBound)
        try container.encode([maxBound.x, maxBound.y, maxBound.z], forKey: .maxBound)
        try container.encode(faceCategories.map { Int($0) }, forKey: .faceCategories)
        try container.encode(faceConfidences, forKey: .faceConfidences)
        try container.encode(texturePatches, forKey: .texturePatches)
        try container.encode(plainPositions, forKey: .plainPositions)
        try container.encode(plainColors, forKey: .plainColors)
        try container.encode(keyframeCount, forKey: .keyframeCount)
        try container.encode(chunkCount, forKey: .chunkCount)
        try container.encode(meanConfidence, forKey: .meanConfidence)
        try container.encode(mvsPointCount, forKey: .mvsPointCount)
        try container.encode(aiDepthUsed, forKey: .aiDepthUsed)
    }
}

// MARK: - Texture

/// Triangles that share one camera photo, with their texture coordinates into it.
struct TexturePatch: Codable {
    let jpeg: Data
    let positions: [Float]   // nine floats per triangle
    let uvs: [Float]         // six floats per triangle
}

// MARK: - Matrix helper

extension simd_float4x4 {
    func apply(_ vector: SIMD3<Float>) -> SIMD3<Float> {
        let transformed = self * SIMD4<Float>(vector.x, vector.y, vector.z, 1)
        return SIMD3<Float>(transformed.x, transformed.y, transformed.z)
    }
}
