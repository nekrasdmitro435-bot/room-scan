//
//  EnvironmentAnalyzer.swift
//  Room Scan
//
//  Estimates room dimensions, uncertainty bounds, surface classification summaries,
//  and furniture clusters from camera-only or LiDAR reconstructions.
//  Never fabricates survey-grade accuracy — always communicates honest uncertainty.
//

import Foundation
import simd

struct DetectedFurniture: Identifiable, Codable {
    let id: UUID
    let category: ScanCategory
    let center: SIMD3<Float>
    let extent: SIMD3<Float>

    var label: String {
        String(format: "%@ (~%.1f × %.1f m)", category.title, extent.x, extent.z)
    }
}

struct RoomAnalysis: Codable {
    let widthMetres: Float
    let depthMetres: Float
    let heightMetres: Float
    /// Honest estimated +/- uncertainty in metres based on capture mode & confidence.
    let uncertaintyMetres: Float
    let floorAreaEstimateSqM: Float
    let detectedFurniture: [DetectedFurniture]
    let confidenceLabel: String

    var dimensionsLabel: String {
        String(
            format: "%.1f × %.1f × %.1f m (±%.2f m)",
            widthMetres, depthMetres, heightMetres, uncertaintyMetres
        )
    }
}

enum EnvironmentAnalyzer {

    /// Analyzes a `ScanSnapshot` to estimate room dimensions, uncertainty, and furniture boxes.
    static func analyze(_ snapshot: ScanSnapshot) -> RoomAnalysis {
        let extent = snapshot.extent
        let w = max(extent.x, 0.1)
        let h = max(extent.y, 0.1)
        let d = max(extent.z, 0.1)

        // Honest uncertainty heuristic:
        // LiDAR has ~2-4 cm drift; camera-only ARKit + MVS has ~5-12 cm depending on confidence
        let baseUncertainty: Float
        switch snapshot.mode {
        case .lidar:
            baseUncertainty = 0.04
        case .hybridCamera:
            let confFactor = 1.0 - min(max(snapshot.meanConfidence, 0.2), 0.95)
            baseUncertainty = 0.05 + confFactor * 0.10
        case .depth:
            baseUncertainty = 0.14
        case .preview:
            baseUncertainty = 0.05
        }

        let confLabel: String
        if snapshot.mode == .lidar {
            confLabel = "High (LiDAR)"
        } else if snapshot.meanConfidence >= 0.65 {
            confLabel = "Good (Hybrid SLAM + MVS)"
        } else if snapshot.meanConfidence >= 0.40 {
            confLabel = "Moderate (Camera estimate)"
        } else {
            confLabel = "Low (Walk more angles)"
        }

        let furniture = detectFurniture(in: snapshot)

        return RoomAnalysis(
            widthMetres: w,
            depthMetres: d,
            heightMetres: h,
            uncertaintyMetres: baseUncertainty,
            floorAreaEstimateSqM: w * d,
            detectedFurniture: furniture,
            confidenceLabel: confLabel
        )
    }

    /// Clusters triangles classified as `.table` or `.seat` into coarse 2D/3D furniture bounding boxes.
    private static func detectFurniture(in snapshot: ScanSnapshot) -> [DetectedFurniture] {
        let triCount = snapshot.meshPositions.count / 9
        guard triCount > 0, snapshot.faceCategories.count == triCount else { return [] }

        // Group furniture centroids on a 0.35 m XZ grid
        let cell: Float = 0.35
        struct Bucket {
            var category: ScanCategory
            var low: SIMD3<Float>
            var high: SIMD3<Float>
            var count: Int
        }
        var grid: [SIMD2<Int32>: Bucket] = [:]

        for t in 0..<triCount {
            let cat = ScanCategory.fromMesh(snapshot.faceCategories[t])
            guard cat == .table || cat == .seat else { continue }
            let base = t * 9
            let c = SIMD3<Float>(
                (snapshot.meshPositions[base] + snapshot.meshPositions[base + 3] + snapshot.meshPositions[base + 6]) / 3.0,
                (snapshot.meshPositions[base + 1] + snapshot.meshPositions[base + 4] + snapshot.meshPositions[base + 7]) / 3.0,
                (snapshot.meshPositions[base + 2] + snapshot.meshPositions[base + 5] + snapshot.meshPositions[base + 8]) / 3.0
            )
            let key = SIMD2<Int32>(Int32(floor(c.x / cell)), Int32(floor(c.z / cell)))
            if var b = grid[key] {
                b.low = simd_min(b.low, c)
                b.high = simd_max(b.high, c)
                b.count += 1
                grid[key] = b
            } else {
                grid[key] = Bucket(category: cat, low: c, high: c, count: 1)
            }
        }

        // Connected-component merge of adjacent furniture cells
        var visited = Set<SIMD2<Int32>>()
        var result: [DetectedFurniture] = []

        for (startKey, startBucket) in grid where !visited.contains(startKey) {
            var queue = [startKey]
            visited.insert(startKey)
            var low = startBucket.low
            var high = startBucket.high
            var count = 0
            var tableVotes = 0
            var seatVotes = 0

            while let current = queue.popLast() {
                guard let b = grid[current] else { continue }
                low = simd_min(low, b.low)
                high = simd_max(high, b.high)
                count += b.count
                if b.category == .table { tableVotes += b.count } else { seatVotes += b.count }

                for dx: Int32 in -1...1 {
                    for dz: Int32 in -1...1 {
                        let nb = SIMD2<Int32>(current.x + dx, current.y + dz)
                        if grid[nb] != nil && !visited.contains(nb) {
                            visited.insert(nb)
                            queue.append(nb)
                        }
                    }
                }
            }

            let ext = high - low
            if count >= 4 && ext.x > 0.25 && ext.z > 0.25 {
                let cat: ScanCategory = tableVotes >= seatVotes ? .table : .seat
                result.append(DetectedFurniture(
                    id: UUID(),
                    category: cat,
                    center: (low + high) * 0.5,
                    extent: ext
                ))
            }
        }

        return Array(result.prefix(12))
    }
}
