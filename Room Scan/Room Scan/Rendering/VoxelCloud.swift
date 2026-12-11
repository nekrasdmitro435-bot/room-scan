//
//  VoxelCloud.swift
//  Room Scan
//
//  Turns surface points into a single voxel geometry so tens of thousands of
//  points draw as one cheap node.
//

import SceneKit
import UIKit
import simd

enum VoxelCloud {

    /// Builds one geometry from the given points, snapped to a voxel grid.
    static func geometry(points: [ScanPoint], voxelSize: Float, maxVoxels: Int) -> SCNGeometry? {
        guard !points.isEmpty, voxelSize > 0, maxVoxels > 0 else { return nil }

        var voxels: [SIMD3<Int32>: SIMD3<Float>] = [:]
        voxels.reserveCapacity(min(points.count, maxVoxels * 2))

        for point in points {
            let key = SIMD3<Int32>(
                Int32((point.x / voxelSize).rounded()),
                Int32((point.y / voxelSize).rounded()),
                Int32((point.z / voxelSize).rounded())
            )
            if voxels[key] == nil {
                voxels[key] = simd_clamp(
                    point.color,
                    SIMD3<Float>(repeating: 0.04),
                    SIMD3<Float>(repeating: 0.99)
                )
            }
        }

        guard !voxels.isEmpty else { return nil }

        var entries = Array(voxels)
        if entries.count > maxVoxels {
            let step = Double(entries.count) / Double(maxVoxels)
            var sampled: [(key: SIMD3<Int32>, value: SIMD3<Float>)] = []
            sampled.reserveCapacity(maxVoxels)
            var cursor = 0.0
            while sampled.count < maxVoxels, Int(cursor) < entries.count {
                sampled.append(entries[Int(cursor)])
                cursor += step
            }
            entries = sampled
        }

        return build(voxels: entries, voxelSize: voxelSize)
    }

    /// Picks a voxel size from the model's size, so the cloud reads at any scale.
    static func adaptiveGeometry(points: [ScanPoint], extent: SIMD3<Float>, maxVoxels: Int) -> SCNGeometry? {
        let largest = Swift.max(extent.x, Swift.max(extent.y, extent.z))
        let size = Swift.min(Swift.max(largest / 46, 0.018), 0.14)
        return geometry(points: points, voxelSize: size, maxVoxels: maxVoxels)
    }

    static func pointMaterial() -> SCNMaterial {
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = UIColor.white
        material.isDoubleSided = true
        material.writesToDepthBuffer = true
        material.readsFromDepthBuffer = true
        return material
    }

    // MARK: - Cube build

    private static func build(
        voxels: [(key: SIMD3<Int32>, value: SIMD3<Float>)],
        voxelSize: Float
    ) -> SCNGeometry {
        let half = voxelSize * 0.42

        let corners: [SIMD3<Float>] = [
            SIMD3<Float>(-1, -1, -1), SIMD3<Float>(1, -1, -1),
            SIMD3<Float>(-1, 1, -1), SIMD3<Float>(1, 1, -1),
            SIMD3<Float>(-1, -1, 1), SIMD3<Float>(1, -1, 1),
            SIMD3<Float>(-1, 1, 1), SIMD3<Float>(1, 1, 1)
        ]

        // Corner indices in two triangles, with a shade for each side.
        let faces: [(Int, Int, Int, Int, Float)] = [
            (4, 5, 7, 6, 0.84), // front
            (1, 0, 2, 3, 0.62), // back
            (5, 1, 3, 7, 0.74), // right
            (0, 4, 6, 2, 0.55), // left
            (2, 6, 7, 3, 1.00), // top
            (0, 1, 5, 4, 0.40) // bottom
        ]

        var vertices: [SCNVector3] = []
        var colors: [Float] = []
        vertices.reserveCapacity(voxels.count * 36)
        colors.reserveCapacity(voxels.count * 108)

        for voxel in voxels {
            let center = SIMD3<Float>(
                Float(voxel.key.x),
                Float(voxel.key.y),
                Float(voxel.key.z)
            ) * voxelSize
            let color = voxel.value

            for face in faces {
                for index in [face.0, face.1, face.2, face.0, face.2, face.3] {
                    let corner = corners[index]
                    vertices.append(SCNVector3(
                        center.x + corner.x * half,
                        center.y + corner.y * half,
                        center.z + corner.z * half
                    ))
                    colors.append(color.x * face.4)
                    colors.append(color.y * face.4)
                    colors.append(color.z * face.4)
                }
            }
        }

        var indices: [Int32] = []
        indices.reserveCapacity(vertices.count)
        for index in 0..<vertices.count {
            indices.append(Int32(index))
        }

        let source = SCNGeometrySource(vertices: vertices)
        let colorData = colors.withUnsafeBytes { Data($0) }
        let colorSource = SCNGeometrySource(
            data: colorData,
            semantic: .color,
            vectorCount: vertices.count,
            usesFloatComponents: true,
            componentsPerVector: 3,
            bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0,
            dataStride: MemoryLayout<Float>.size * 3
        )
        let indexData = indices.withUnsafeBytes { Data($0) }
        let element = SCNGeometryElement(
            data: indexData,
            primitiveType: .triangles,
            primitiveCount: vertices.count / 3,
            bytesPerIndex: MemoryLayout<Int32>.size
        )

        let geometry = SCNGeometry(sources: [source, colorSource], elements: [element])
        geometry.firstMaterial = pointMaterial()
        return geometry
    }
}
