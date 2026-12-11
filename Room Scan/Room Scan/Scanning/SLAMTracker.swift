//
//  SLAMTracker.swift
//  Room Scan
//
//  Manages ARKit Visual SLAM pose tracking, motion velocity estimation,
//  tracking-quality gating, interruption recovery, plane anchor bookkeeping,
//  and spatial coverage tracking without assuming LiDAR hardware.
//

import ARKit
import Foundation
import simd

// MARK: - Tracking quality

enum TrackingQuality: Equatable {
    case normal
    case initializing
    case excessiveMotion
    case insufficientFeatures
    case relocalizing
    case interrupted
    case unavailable

    var isReliableForFusion: Bool {
        self == .normal
    }

    var label: String {
        switch self {
        case .normal: return "Tracking"
        case .initializing: return "Starting"
        case .excessiveMotion: return "Slow down"
        case .insufficientFeatures: return "Need texture"
        case .relocalizing: return "Relocalizing"
        case .interrupted: return "Paused"
        case .unavailable: return "Searching"
        }
    }

    var guidanceHint: String? {
        switch self {
        case .normal: return nil
        case .initializing: return "Move slowly side-to-side to initialize spatial tracking"
        case .excessiveMotion: return "Move more slowly to avoid motion blur"
        case .insufficientFeatures: return "Point at textured surfaces or furniture corners"
        case .relocalizing: return "Return to a previously scanned area to relocalize"
        case .interrupted: return "Tracking paused — hold steady to resume"
        case .unavailable: return "Searching for visual landmarks"
        }
    }

    static func from(_ state: ARCamera.TrackingState) -> TrackingQuality {
        switch state {
        case .normal:
            return .normal
        case .notAvailable:
            return .unavailable
        case .limited(let reason):
            switch reason {
            case .initializing: return .initializing
            case .excessiveMotion: return .excessiveMotion
            case .insufficientFeatures: return .insufficientFeatures
            case .relocalizing: return .relocalizing
            @unknown default: return .unavailable
            }
        @unknown default:
            return .unavailable
        }
    }
}

// MARK: - Camera pose sample

struct CameraPoseSample {
    let timestamp: TimeInterval
    let transform: simd_float4x4
    let position: SIMD3<Float>
    let forward: SIMD3<Float>
    let linearSpeed: Float      // metres / second
    let angularSpeed: Float     // radians / second
    let quality: TrackingQuality
}

// MARK: - Plane surface record

struct TrackedPlane {
    let identifier: UUID
    let transform: simd_float4x4
    let center: SIMD3<Float>
    let normal: SIMD3<Float>
    let extent: SIMD2<Float>
    let alignment: ARPlaneAnchor.Alignment
    let category: ScanCategory
    let polygonVertices: [SIMD3<Float>] // local XZ vertices on the plane
    let area: Float
    let updatedAt: TimeInterval
}

// MARK: - Coverage cell

struct CoverageCell: Hashable {
    let x: Int32
    let y: Int32
    let z: Int32
}

// MARK: - SLAM Tracker

final class SLAMTracker {

    private(set) var latestPose: CameraPoseSample?
    private(set) var trajectory: [SIMD3<Float>] = []
    private(set) var totalDistanceWalked: Float = 0
    private(set) var trackedPlanes: [UUID: TrackedPlane] = [:]
    private(set) var quality: TrackingQuality = .unavailable
    private(set) var interruptionCount: Int = 0
    private(set) var wasInterrupted: Bool = false

    /// Tracks spatial cells (0.45 m) observed by the camera frustum + view directions
    /// to quantify room coverage and highlight under-scanned areas.
    private var observedCells: [CoverageCell: UInt8] = [:] // bitmask of 8 azimuthal octants
    private let coverageCellSize: Float = 0.45
    private var lastTrajectoryPoint: SIMD3<Float>?

    func reset() {
        latestPose = nil
        trajectory.removeAll(keepingCapacity: true)
        totalDistanceWalked = 0
        trackedPlanes.removeAll(keepingCapacity: true)
        observedCells.removeAll(keepingCapacity: true)
        quality = .unavailable
        interruptionCount = 0
        wasInterrupted = false
        lastTrajectoryPoint = nil
    }

    /// Processes an incoming ARFrame and returns the pose sample.
    /// Does NOT reset world geometry when tracking degrades or interrupts.
    @discardableResult
    func update(with frame: ARFrame) -> CameraPoseSample {
        let transform = frame.camera.transform
        let pos = SIMD3<Float>(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z)
        let fwd = simd_normalize(-SIMD3<Float>(transform.columns.2.x, transform.columns.2.y, transform.columns.2.z))
        let q = TrackingQuality.from(frame.camera.trackingState)
        quality = q

        var linearSpeed: Float = 0
        var angularSpeed: Float = 0

        if let prev = latestPose {
            let dt = Float(max(frame.timestamp - prev.timestamp, 1e-4))
            if dt < 1.0 {
                let dist = simd_distance(pos, prev.position)
                linearSpeed = dist / dt
                let dotVal = min(max(simd_dot(fwd, prev.forward), -1), 1)
                angularSpeed = acos(dotVal) / dt

                if q.isReliableForFusion && dist > 0.005 && dist < 1.5 {
                    totalDistanceWalked += dist
                }
            }
        }

        if q.isReliableForFusion {
            if let last = lastTrajectoryPoint {
                if simd_distance(pos, last) >= 0.08 {
                    trajectory.append(pos)
                    lastTrajectoryPoint = pos
                }
            } else {
                trajectory.append(pos)
                lastTrajectoryPoint = pos
            }

            // Update frustum coverage from observed feature points
            if let raw = frame.rawFeaturePoints {
                recordCoverage(points: raw.points, cameraPosition: pos)
            }
        }

        // Update tracked ARPlaneAnchors (works on iPhone 15 without LiDAR)
        for case let plane as ARPlaneAnchor in frame.anchors {
            updatePlane(plane, timestamp: frame.timestamp)
        }

        let sample = CameraPoseSample(
            timestamp: frame.timestamp,
            transform: transform,
            position: pos,
            forward: fwd,
            linearSpeed: linearSpeed,
            angularSpeed: angularSpeed,
            quality: q
        )
        latestPose = sample
        return sample
    }

    func markInterrupted() {
        wasInterrupted = true
        interruptionCount += 1
        quality = .interrupted
    }

    func markInterruptionEnded() {
        wasInterrupted = false
        quality = .relocalizing
    }

    /// True when the camera is moving slowly enough for sharp keyframes and reliable fusion.
    var isCameraSteady: Bool {
        guard let pose = latestPose, pose.quality.isReliableForFusion else { return false }
        return pose.linearSpeed < 1.15 && pose.angularSpeed < 1.35
    }

    /// Estimated spatial coverage [0, 1] combining observed cells and multi-angle diversity.
    var coverageScore: Double {
        guard !observedCells.isEmpty else { return 0 }
        var wellObserved = 0
        for mask in observedCells.values {
            if mask.nonzeroBitCount >= 2 {
                wellObserved += 1
            }
        }
        let cellFraction = min(1.0, Double(observedCells.count) / 140.0)
        let multiViewFraction = min(1.0, Double(wellObserved) / 55.0)
        return min(1.0, cellFraction * 0.55 + multiViewFraction * 0.45)
    }

    /// Returns world-space centres of cells observed from only 1 angle (need more viewpoints).
    func underObservedCells(limit: Int = 24) -> [SIMD3<Float>] {
        var result: [SIMD3<Float>] = []
        result.reserveCapacity(min(limit, observedCells.count))
        for (cell, mask) in observedCells where mask.nonzeroBitCount == 1 {
            result.append(SIMD3<Float>(
                (Float(cell.x) + 0.5) * coverageCellSize,
                (Float(cell.y) + 0.5) * coverageCellSize,
                (Float(cell.z) + 0.5) * coverageCellSize
            ))
            if result.count >= limit { break }
        }
        return result
    }

    // MARK: - Private helpers

    private func recordCoverage(points: [SIMD3<Float>], cameraPosition: SIMD3<Float>) {
        let step = max(1, points.count / 48)
        var i = 0
        while i < points.count {
            let p = points[i]
            let cell = CoverageCell(
                x: Int32(floor(p.x / coverageCellSize)),
                y: Int32(floor(p.y / coverageCellSize)),
                z: Int32(floor(p.z / coverageCellSize))
            )
            let dir = p - cameraPosition
            let angle = atan2(dir.z, dir.x) // -pi..pi
            let octant = UInt8(min(max(Int(((angle + .pi) / (2 * .pi)) * 8), 0), 7))
            observedCells[cell, default: 0] |= (1 << octant)
            i += step
        }
    }

    private func updatePlane(_ anchor: ARPlaneAnchor, timestamp: TimeInterval) {
        let transform = anchor.transform
        let localCenter = anchor.center
        let worldCenter = transform.apply(localCenter)
        let normal = simd_normalize(SIMD3<Float>(transform.columns.1.x, transform.columns.1.y, transform.columns.1.z))
        let extent = SIMD2<Float>(anchor.planeExtent.width, anchor.planeExtent.height)
        let area = extent.x * extent.y
        guard area > 0.04 else { return }

        let category = Self.mapClassification(anchor.classification, alignment: anchor.alignment, centerY: worldCenter.y)
        let boundary = anchor.geometry.boundaryVertices

        trackedPlanes[anchor.identifier] = TrackedPlane(
            identifier: anchor.identifier,
            transform: transform,
            center: worldCenter,
            normal: normal,
            extent: extent,
            alignment: anchor.alignment,
            category: category,
            polygonVertices: boundary,
            area: area,
            updatedAt: timestamp
        )
    }

    private static func mapClassification(
        _ classification: ARPlaneAnchor.Classification,
        alignment: ARPlaneAnchor.Alignment,
        centerY: Float
    ) -> ScanCategory {
        switch classification {
        case .floor: return .floor
        case .ceiling: return .ceiling
        case .wall: return .wall
        case .table: return .table
        case .seat: return .seat
        case .window: return .window
        case .door: return .door
        default:
            if alignment == .vertical { return .wall }
            if centerY < -0.5 { return .floor }
            if centerY > 1.2 { return .ceiling }
            return .table
        }
    }
}
