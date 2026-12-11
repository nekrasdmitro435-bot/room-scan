//
//  DevicePerformanceMonitor.swift
//  Room Scan
//
//  Monitors thermal state and available memory on iPhone 15 (A16 Bionic, 6 GB RAM)
//  and dynamically adapts reconstruction budgets so ARKit tracking and UI never stall.
//

import Foundation
import os

// MARK: - Quality tier

enum ReconstructionQualityTier: Int, Comparable, Codable, CaseIterable {
    case minimal = 0
    case conservative = 1
    case balanced = 2
    case high = 3

    static func < (lhs: ReconstructionQualityTier, rhs: ReconstructionQualityTier) -> Bool {
        lhs.rawValue < rhs.rawValue
    }

    var label: String {
        switch self {
        case .high: return "High"
        case .balanced: return "Balanced"
        case .conservative: return "Thermal Safe"
        case .minimal: return "Low Power"
        }
    }

    /// World-space voxel resolution in metres for the unified volume.
    var voxelSize: Float {
        switch self {
        case .high: return 0.035
        case .balanced: return 0.045
        case .conservative: return 0.055
        case .minimal: return 0.070
        }
    }

    /// Minimum translation (metres) before capturing a new keyframe.
    var keyframeSpacing: Float {
        switch self {
        case .high: return 0.18
        case .balanced: return 0.24
        case .conservative: return 0.34
        case .minimal: return 0.45
        }
    }

    /// Maximum keyframes retained in RAM simultaneously.
    var maxKeyframes: Int {
        switch self {
        case .high: return 64
        case .balanced: return 48
        case .conservative: return 32
        case .minimal: return 20
        }
    }

    /// Maximum MVS keypoints extracted per keyframe.
    var mvsFeatureBudget: Int {
        switch self {
        case .high: return 480
        case .balanced: return 320
        case .conservative: return 180
        case .minimal: return 96
        }
    }

    /// Minimum interval (seconds) between monocular AI depth inferences.
    var depthInferenceInterval: TimeInterval {
        switch self {
        case .high: return 0.45
        case .balanced: return 0.75
        case .conservative: return 1.25
        case .minimal: return 2.20
        }
    }

    /// Minimum interval (seconds) between live mesh rebuilds.
    var liveMeshInterval: TimeInterval {
        switch self {
        case .high: return 0.35
        case .balanced: return 0.50
        case .conservative: return 0.85
        case .minimal: return 1.30
        }
    }

    /// Maximum total voxels stored in the unified volume to respect 6 GB RAM.
    var maxVolumeVoxels: Int {
        switch self {
        case .high: return 180_000
        case .balanced: return 130_000
        case .conservative: return 85_000
        case .minimal: return 50_000
        }
    }

    /// Maximum triangles emitted for the live preview mesh.
    var liveMeshTriangleBudget: Int {
        switch self {
        case .high: return 48_000
        case .balanced: return 32_000
        case .conservative: return 18_000
        case .minimal: return 10_000
        }
    }

    /// Target JPEG width for stored keyframe textures.
    var textureWidth: Int {
        switch self {
        case .high: return 1024
        case .balanced: return 896
        case .conservative: return 768
        case .minimal: return 640
        }
    }
}

// MARK: - Processing queues

/// Enforces strict 3-tier execution priority so background reconstruction never
/// preempts ARKit tracking or SwiftUI rendering.
enum ReconstructionQueues {
    /// HIGH PRIORITY: ARKit frame delegate & tracking state updates.
    static let tracking = DispatchQueue(
        label: "roomscan.high.tracking",
        qos: .userInteractive
    )

    /// MEDIUM PRIORITY: Point fusion, plane integration, lightweight depth & live mesh updates.
    static let fusion = DispatchQueue(
        label: "roomscan.medium.fusion",
        qos: .userInitiated
    )

    /// BACKGROUND PRIORITY: MVS feature matching, triangulation, mesh refinement, texture baking.
    static let refinement = DispatchQueue(
        label: "roomscan.background.refinement",
        qos: .utility
    )
}

// MARK: - Performance monitor

final class DevicePerformanceMonitor: ObservableObject {

    @Published private(set) var thermalState: ProcessInfo.ThermalState = ProcessInfo.processInfo.thermalState
    @Published private(set) var availableMemoryMB: Int = 0
    @Published private(set) var qualityTier: ReconstructionQualityTier = .high

    /// Thread-safe snapshot of the current quality tier for background queues.
    private let lock = NSLock()
    private var _currentTier: ReconstructionQualityTier = .high
    private var timer: Timer?
    private var observer: NSObjectProtocol?

    var currentTier: ReconstructionQualityTier {
        lock.lock()
        defer { lock.unlock() }
        return _currentTier
    }

    var thermalLabel: String {
        switch thermalState {
        case .nominal: return "Nominal"
        case .fair: return "Warm"
        case .serious: return "Hot"
        case .critical: return "Critical"
        @unknown default: return "Nominal"
        }
    }

    init() {
        refresh()
        observer = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.refresh()
        }
    }

    deinit {
        stopMonitoring()
        if let observer {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    func startMonitoring() {
        refresh()
        timer?.invalidate()
        let t = Timer(timeInterval: 2.0, repeats: true) { [weak self] _ in
            self?.refresh()
        }
        RunLoop.main.add(t, forMode: .common)
        timer = t
    }

    func stopMonitoring() {
        timer?.invalidate()
        timer = nil
    }

    func refresh() {
        let thermal = ProcessInfo.processInfo.thermalState
        let availBytes = os_proc_available_memory()
        let availMB = Int(availBytes / (1024 * 1024))

        let tier = Self.computeTier(thermal: thermal, availableMemoryMB: availMB)

        lock.lock()
        _currentTier = tier
        lock.unlock()

        if Thread.isMainThread {
            thermalState = thermal
            availableMemoryMB = availMB
            qualityTier = tier
        } else {
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.thermalState = thermal
                self.availableMemoryMB = availMB
                self.qualityTier = tier
            }
        }
    }

    static func computeTier(
        thermal: ProcessInfo.ThermalState,
        availableMemoryMB: Int
    ) -> ReconstructionQualityTier {
        var tier: ReconstructionQualityTier
        switch thermal {
        case .nominal: tier = .high
        case .fair: tier = .balanced
        case .serious: tier = .conservative
        case .critical: tier = .minimal
        @unknown default: tier = .balanced
        }

        // Respect the 6 GB RAM ceiling on iPhone 15: iOS typically grants ~2.5-3.2 GB
        // jetsam headroom to a foreground app. Throttle gracefully before pressure spikes.
        if availableMemoryMB > 0 {
            if availableMemoryMB < 320 {
                tier = min(tier, .minimal)
            } else if availableMemoryMB < 650 {
                tier = min(tier, .conservative)
            } else if availableMemoryMB < 1100 {
                tier = min(tier, .balanced)
            }
        }
        return tier
    }
}
