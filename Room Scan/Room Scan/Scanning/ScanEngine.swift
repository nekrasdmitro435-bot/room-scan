//
//  ScanEngine.swift
//  Room Scan
//
//  Orchestrates the Hybrid 3D Reconstruction Engine optimized for iPhone 15
//  (A16 Bionic, 5-core GPU, 16-core Neural Engine, 6 GB RAM, no LiDAR):
//    - HIGH PRIORITY:       ARKit Visual SLAM tracking & pose stability
//    - MEDIUM PRIORITY:     Feature fusion, ARPlaneAnchor geometry, AI depth, live chunk meshing
//    - BACKGROUND PRIORITY: Multi-View Stereo triangulation, post-scan refinement, texture baking
//

import ARKit
import AVFoundation
import Combine
import Foundation
import simd

final class ScanEngine: NSObject, ObservableObject {

    enum Phase: Equatable {
        case idle
        case scanning
        case refining(Double)
        case finished
        case blocked(String)
    }

    /// Triangles of the live reconstruction as it grows, including per-triangle confidence
    /// for coverage visualization.
    struct MeshSample {
        let positions: [Float]
        let colors: [Float]
        let confidences: [Float]
        let version: Int
    }

    // MARK: Published state

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var mode: ScanMode = .hybridCamera
    @Published private(set) var usesCamera = false
    @Published private(set) var pointCount = 0
    @Published private(set) var triangleCount = 0
    @Published private(set) var surfaceCount = 0
    @Published private(set) var keyframeCount = 0
    @Published private(set) var mvsPointCount = 0
    @Published private(set) var chunkCount = 0
    @Published private(set) var coverage: Double = 0
    @Published private(set) var elapsed: TimeInterval = 0
    @Published private(set) var statusLabel = "Ready"
    @Published private(set) var trackingGuidance: String?
    @Published private(set) var trackingReady = false
    @Published private(set) var overlayPoints: [ScanPoint] = []
    @Published private(set) var underObservedCells: [SIMD3<Float>] = []
    @Published private(set) var snapshot: ScanSnapshot?
    @Published private(set) var liveMesh: MeshSample?
    @Published private(set) var qualityTier: ReconstructionQualityTier = .high
    @Published private(set) var thermalLabel: String = "Nominal"
    @Published private(set) var depthModelStatus: DepthModelStatus = .modelNotBundled

    static let runsOnSimulator: Bool = {
        #if targetEnvironment(simulator)
        return true
        #else
        return false
        #endif
    }()

    let session = ARSession()
    let performanceMonitor = DevicePerformanceMonitor()

    // MARK: Hybrid pipeline components

    private let slamTracker = SLAMTracker()
    private let keyframeManager = KeyframeManager()
    private let mvsEngine = MultiViewStereo()
    private let depthEstimator = MonocularDepthEstimator()
    private let metalPipeline = MetalReconstructionPipeline()
    private let unifiedVolume = UnifiedVolume()

    /// Optional LiDAR mesh anchors (ONLY populated on Pro devices that actually support LiDAR).
    private var lidarMeshAnchors: [UUID: ARMeshAnchor] = [:]

    // Non-blocking backpressure flags so ARKit delegate & frame buffer pool never stall
    private let workLock = NSLock()
    private var fusionInFlight = false
    private var mvsInFlight = false
    private var depthInFlight = false
    private var meshRebuildInFlight = false

    private var demoRoom: DemoRoom?
    private var demoIndex = 0
    private var ticker: Timer?
    private var startedAt = Date()
    private var lastPreviewPublish: TimeInterval = 0
    private var lastDemoPreview: TimeInterval = 0
    private var lastLiveMeshPublish: TimeInterval = 0
    private var frameCounter = 0
    private var liveMeshVersion = 0
    private var totalMVSPoints = 0
    private var aiDepthUsedInSession = false
    private var perfCancellable: AnyCancellable?

    var isScanning: Bool { phase == .scanning }

    var isRefining: Bool {
        if case .refining = phase { return true }
        return false
    }

    /// Exposes sharp keyframes from the last scan for optional 3DGS dataset export (thread-safe).
    var capturedKeyframes: [ReconstructionKeyframe] {
        ReconstructionQueues.fusion.sync {
            keyframeManager.keyframes
        }
    }

    override init() {
        super.init()
        depthModelStatus = depthEstimator.status
        perfCancellable = performanceMonitor.$qualityTier
            .receive(on: DispatchQueue.main)
            .sink { [weak self] tier in
                guard let self else { return }
                self.qualityTier = tier
                self.thermalLabel = self.performanceMonitor.thermalLabel
            }
    }

    // MARK: - Control

    func start() {
        guard phase != .scanning && !isRefining else { return }
        reset()

        if Self.runsOnSimulator || !ARWorldTrackingConfiguration.isSupported {
            startPreview()
            return
        }

        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startLive()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self else { return }
                    if granted {
                        self.startLive()
                    } else {
                        self.phase = .blocked("Camera access is off")
                        self.usesCamera = false
                        self.trackingReady = false
                        self.statusLabel = "Camera off"
                    }
                }
            }
        default:
            phase = .blocked("Camera access is off")
            usesCamera = false
            trackingReady = false
            statusLabel = "Camera off"
        }
    }

    func stop() {
        guard phase == .scanning else { return }
        ticker?.invalidate()
        ticker = nil
        performanceMonitor.stopMonitoring()
        elapsed = Date().timeIntervalSince(startedAt)

        if let room = demoRoom {
            let progress = min(1, elapsed / DemoRoom.revealDuration)
            let radius = max(1.1, Float(progress) * (room.maxRadius + 0.8))
            let captured = room.snapshot(radius: radius, duration: elapsed)
            demoRoom = nil
            demoIndex = 0
            overlayPoints = []
            underObservedCells = []
            pointCount = captured.pointCount
            triangleCount = captured.triangleCount
            surfaceCount = captured.triangleCount
            coverage = max(coverage, min(1, Double(progress)))
            snapshot = captured
            phase = .finished
            statusLabel = "Complete"
            trackingReady = true
            return
        }

        session.pause()
        phase = .refining(0.05)
        statusLabel = "Refining"
        trackingGuidance = "Optimizing mesh & projecting camera textures..."

        let captureMode = mode
        let duration = elapsed

        ReconstructionQueues.refinement.async { [weak self] in
            guard let self else { return }
            let captured = self.buildFinalSnapshot(mode: captureMode, duration: duration) { prog in
                DispatchQueue.main.async {
                    self.phase = .refining(prog)
                }
            }
            DispatchQueue.main.async {
                self.pointCount = captured.pointCount
                self.triangleCount = captured.triangleCount
                self.surfaceCount = captured.triangleCount
                self.chunkCount = captured.chunkCount
                self.snapshot = captured
                self.trackingGuidance = nil
                self.statusLabel = "Complete"
                self.trackingReady = true
                self.phase = .finished
            }
        }
    }

    /// Runs a demo capture even when the camera is unavailable (Simulator or denied permission).
    func startPreviewScan() {
        guard phase != .scanning && !isRefining else { return }
        reset()
        startPreview()
    }

    func clear() {
        if phase == .scanning {
            stop()
        }
        reset()
        phase = .idle
        usesCamera = false
        statusLabel = "Ready"
        trackingGuidance = nil
        trackingReady = false
    }

    /// Keeps the engine as the session's delegate after an ARSCNView is attached.
    func claimSession() {
        guard phase == .scanning, usesCamera else { return }
        session.delegateQueue = ReconstructionQueues.tracking
        session.delegate = self
    }

    // MARK: - Session setup

    private func reset() {
        snapshot = nil
        overlayPoints = []
        underObservedCells = []
        liveMesh = nil
        pointCount = 0
        triangleCount = 0
        surfaceCount = 0
        keyframeCount = 0
        mvsPointCount = 0
        chunkCount = 0
        coverage = 0
        elapsed = 0
        trackingGuidance = nil
        demoRoom = nil
        demoIndex = 0
        lastPreviewPublish = 0
        lastDemoPreview = 0
        lastLiveMeshPublish = 0
        frameCounter = 0
        liveMeshVersion = 0
        totalMVSPoints = 0
        aiDepthUsedInSession = false

        let initialVoxelSize = performanceMonitor.currentTier.voxelSize
        // Reset tracking-owned state on `tracking` queue to prevent concurrent mutation races.
        ReconstructionQueues.tracking.async { [weak self] in
            guard let self else { return }
            self.slamTracker.reset()
            self.lidarMeshAnchors.removeAll()
            self.frameCounter = 0
            self.lastPreviewPublish = 0
        }
        // Reset fusion-owned state on `fusion` queue.
        ReconstructionQueues.fusion.async { [weak self] in
            guard let self else { return }
            self.keyframeManager.reset()
            self.mvsEngine.reset()
            self.depthEstimator.reset()
            self.unifiedVolume.reset(voxelSize: initialVoxelSize)
            self.totalMVSPoints = 0
            self.aiDepthUsedInSession = false
            self.lastLiveMeshPublish = 0
            self.liveMeshVersion = 0
        }
    }

    private func startLive() {
        let configuration = ARWorldTrackingConfiguration()
        configuration.planeDetection = [.horizontal, .vertical]
        configuration.environmentTexturing = .automatic
        configuration.isAutoFocusEnabled = true

        // Honest hardware detection: iPhone 15 has NO LiDAR; only enable LiDAR APIs on devices that support them.
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.meshWithClassification) {
            configuration.sceneReconstruction = .meshWithClassification
            mode = .lidar
        } else {
            mode = .hybridCamera
        }

        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            configuration.frameSemantics.insert(.sceneDepth)
        }

        performanceMonitor.startMonitoring()
        session.delegateQueue = ReconstructionQueues.tracking
        session.delegate = self
        usesCamera = true
        trackingReady = false
        statusLabel = "Starting"
        trackingGuidance = "Move slowly side-to-side to initialize tracking"
        startedAt = Date()
        phase = .scanning
        startTicker()
        session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
    }

    private func startPreview() {
        usesCamera = false
        mode = .preview
        trackingReady = true
        statusLabel = "Preview"
        trackingGuidance = "Simulated room scan (Simulator / Preview)"
        demoRoom = DemoRoom.shared
        demoIndex = 0
        startedAt = Date()
        phase = .scanning
        startTicker()
        tick()
    }

    // MARK: - Ticker

    private func startTicker() {
        ticker?.invalidate()
        let timer = Timer(timeInterval: 0.1, repeats: true) { [weak self] _ in
            self?.tick()
        }
        RunLoop.main.add(timer, forMode: .common)
        ticker = timer
    }

    private func tick() {
        guard phase == .scanning else { return }
        elapsed = Date().timeIntervalSince(startedAt)

        guard let room = demoRoom else { return }
        let progress = min(1, elapsed / DemoRoom.revealDuration)
        let radius = max(1.1, Float(progress) * (room.maxRadius + 0.8))

        demoIndex = room.revealedCount(radius: radius)
        pointCount = demoIndex
        triangleCount = Int((Double(room.triangleCount) * min(1, Double(progress) * 1.1)).rounded())
        surfaceCount = triangleCount
        coverage = min(1, Double(progress) * 1.04)

        guard lastDemoPreview == 0 || elapsed - lastDemoPreview > 0.22 else { return }
        lastDemoPreview = max(elapsed, 0.001)
        overlayPoints = room.previewPoints(upTo: demoIndex, limit: 900)
    }

    // MARK: - Final snapshot & post-scan refinement

    private func buildFinalSnapshot(
        mode: ScanMode,
        duration: TimeInterval,
        progress: @escaping (Double) -> Void
    ) -> ScanSnapshot {
        // Drain both tracking and fusion queues cleanly before reading shared state.
        let lidarSnapshot: [ARMeshAnchor] = ReconstructionQueues.tracking.sync {
            Array(self.lidarMeshAnchors.values)
        }
        let (keyframes, mvsCount, usedAI) = ReconstructionQueues.fusion.sync {
            (self.keyframeManager.keyframes, self.totalMVSPoints, self.aiDepthUsedInSession)
        }

        if mode == .lidar && !lidarSnapshot.isEmpty {
            return buildLiDARSnapshot(
                anchors: lidarSnapshot,
                duration: duration,
                keyframes: keyframes,
                mvsCount: mvsCount,
                progress: progress
            )
        }

        // Camera-only Hybrid 3D Reconstruction (iPhone 15 primary path)
        let colorLookup: (SIMD3<Float>, SIMD3<Float>) -> SIMD3<Float>? = { [weak self] pos, normal in
            self?.keyframeManager.bestColor(at: pos, normal: normal)
        }

        let refined = unifiedVolume.buildRefinedReconstruction(
            colorLookup: colorLookup,
            maxTriangles: 110_000
        ) { volumeProg in
            progress(0.05 + volumeProg * 0.65)
        }

        progress(0.75)
        let baked = TextureReconstructor.bake(
            positions: refined.positions,
            fallbackColors: refined.colors,
            keyframes: keyframes
        )
        progress(0.98)

        return ScanSnapshot(
            createdAt: Date(),
            mode: mode,
            duration: duration,
            points: refined.points,
            meshPositions: refined.positions,
            meshColors: refined.colors,
            categoryFaces: refined.categoryFaces,
            minBound: refined.minBound,
            maxBound: refined.maxBound,
            faceCategories: refined.faceCategories,
            faceConfidences: refined.confidences,
            texturePatches: baked.patches,
            plainPositions: baked.plainPositions,
            plainColors: baked.plainColors,
            keyframeCount: keyframes.count,
            chunkCount: refined.chunkCount,
            meanConfidence: refined.meanConfidence,
            mvsPointCount: mvsCount,
            aiDepthUsed: usedAI
        )
    }

    private func buildLiDARSnapshot(
        anchors: [ARMeshAnchor],
        duration: TimeInterval,
        keyframes: [ReconstructionKeyframe],
        mvsCount: Int,
        progress: @escaping (Double) -> Void
    ) -> ScanSnapshot {
        progress(0.20)
        var positions: [Float] = []
        var colors: [Float] = []
        var faces: [ScanCategory: Int] = [:]
        var faceCodes: [UInt8] = []
        var low = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var high = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)

        let points = unifiedVolume.previewPoints(limit: 80_000)
        for p in points {
            low = simd_min(low, p.position)
            high = simd_max(high, p.position)
        }

        for anchor in anchors {
            extractLiDAR(
                anchor: anchor,
                into: &positions,
                colors: &colors,
                faces: &faces,
                codes: &faceCodes
            )
        }

        var idx = 0
        while idx + 2 < positions.count {
            let v = SIMD3<Float>(positions[idx], positions[idx + 1], positions[idx + 2])
            low = simd_min(low, v)
            high = simd_max(high, v)
            idx += 3
        }
        if low.x > high.x { low = .zero; high = .zero }

        progress(0.65)
        let baked = TextureReconstructor.bake(
            positions: positions,
            fallbackColors: colors,
            keyframes: keyframes
        )
        let confidences = [Float](repeating: 0.95, count: positions.count / 9)
        progress(0.98)

        return ScanSnapshot(
            createdAt: Date(),
            mode: .lidar,
            duration: duration,
            points: points,
            meshPositions: positions,
            meshColors: colors,
            categoryFaces: faces,
            minBound: low,
            maxBound: high,
            faceCategories: faceCodes,
            faceConfidences: confidences,
            texturePatches: baked.patches,
            plainPositions: baked.plainPositions,
            plainColors: baked.plainColors,
            keyframeCount: keyframes.count,
            chunkCount: unifiedVolume.chunkCount,
            meanConfidence: 0.95,
            mvsPointCount: mvsCount,
            aiDepthUsed: false
        )
    }

    private func extractLiDAR(
        anchor: ARMeshAnchor,
        into positions: inout [Float],
        colors: inout [Float],
        faces: inout [ScanCategory: Int],
        codes: inout [UInt8]
    ) {
        let geometry = anchor.geometry
        guard geometry.faces.primitiveType == .triangle else { return }

        let vertexCount = geometry.vertices.count
        let faceCount = geometry.faces.count
        guard vertexCount > 0, faceCount > 0, geometry.vertices.stride >= 12 else { return }

        var vertices: [SIMD3<Float>] = []
        vertices.reserveCapacity(vertexCount)
        let vertexBase = geometry.vertices.buffer.contents()
        let vertexStride = geometry.vertices.stride
        let vertexOffset = geometry.vertices.offset

        for i in 0..<vertexCount {
            let raw = vertexBase
                .advanced(by: vertexOffset + i * vertexStride)
                .assumingMemoryBound(to: (Float, Float, Float).self)
                .pointee
            vertices.append(SIMD3<Float>(raw.0, raw.1, raw.2))
        }

        let faceBase = geometry.faces.buffer.contents()
        let twoByte = geometry.faces.bytesPerIndex == 2

        var classifications: [UInt8]?
        if let source = geometry.classification, source.count >= faceCount {
            let ptr = source.buffer.contents()
                .advanced(by: source.offset)
                .assumingMemoryBound(to: UInt8.self)
            classifications = (0..<faceCount).map { ptr[$0] }
        }

        let transform = anchor.transform
        let vertexLimit = 900_000

        for face in 0..<faceCount {
            if positions.count >= vertexLimit { break }
            let i0: Int
            let i1: Int
            let i2: Int
            if twoByte {
                let ptr = faceBase.assumingMemoryBound(to: UInt16.self)
                i0 = Int(ptr[face * 3]); i1 = Int(ptr[face * 3 + 1]); i2 = Int(ptr[face * 3 + 2])
            } else {
                let ptr = faceBase.assumingMemoryBound(to: UInt32.self)
                i0 = Int(ptr[face * 3]); i1 = Int(ptr[face * 3 + 1]); i2 = Int(ptr[face * 3 + 2])
            }
            guard i0 < vertices.count, i1 < vertices.count, i2 < vertices.count else { continue }

            let a = transform.apply(vertices[i0])
            let b = transform.apply(vertices[i1])
            let c = transform.apply(vertices[i2])

            let code = classifications?[face] ?? 0
            let category = ScanCategory.fromMesh(code)
            faces[category, default: 0] += 1
            codes.append(code)
            let fallback = category.meshColor(at: (a + b + c) / 3)

            for corner in [a, b, c] {
                positions.append(corner.x); positions.append(corner.y); positions.append(corner.z)
                let col = keyframeManager.bestColor(at: corner) ?? fallback
                colors.append(col.x); colors.append(col.y); colors.append(col.z)
            }
        }
    }
}

// MARK: - ARSessionDelegate (HIGH PRIORITY)

extension ScanEngine: ARSessionDelegate {

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        frameCounter += 1
        let tier = performanceMonitor.currentTier

        // 1. HIGH PRIORITY: Update ARKit SLAM pose, velocity, planes, coverage
        let pose = slamTracker.update(with: frame)

        // Store LiDAR anchors if hardware actually provides them
        var lidarTris = 0
        for case let anchor as ARMeshAnchor in frame.anchors {
            lidarMeshAnchors[anchor.identifier] = anchor
            lidarTris += anchor.geometry.faces.count
        }

        // Only fuse geometry when tracking is normal (never corrupt world map on glitches)
        guard pose.quality.isReliableForFusion else {
            return
        }

        let rawPoints = (frameCounter % 2 == 0) ? (frame.rawFeaturePoints?.points ?? []) : []
        let trackedPlanes = (frameCounter % 8 == 0) ? slamTracker.trackedPlanes : [:]
        let shouldConsiderKeyframe = (frameCounter % 3 == 0)
        let shouldRebuildMesh = (frameCounter % 6 == 0)
        let shouldPublishHUD = (frame.timestamp - lastPreviewPublish > 0.28)
        if shouldPublishHUD { lastPreviewPublish = frame.timestamp }
        // Snapshot tracking-owned coverage values on `tracking` queue (zero data race!)
        let coverageSnapshot = shouldPublishHUD ? slamTracker.coverageScore : 0
        let underObsSnapshot = shouldPublishHUD ? slamTracker.underObservedCells(limit: 18) : []

        // Backpressure: drop fusion tick cleanly if previous tick is still running,
        // preventing ARKit's CVPixelBuffer/ARFrame pool from ever starving.
        workLock.lock()
        guard !fusionInFlight else {
            workLock.unlock()
            return
        }
        fusionInFlight = true
        workLock.unlock()

        // 2. MEDIUM PRIORITY: Fuse points, planes, keyframes & incremental chunk mesh
        ReconstructionQueues.fusion.async { [weak self] in
            guard let self else { return }
            defer {
                self.workLock.lock()
                self.fusionInFlight = false
                self.workLock.unlock()
            }
            let maxVoxels = tier.maxVolumeVoxels

            // Consider capturing a sharp keyframe
            var newKeyframe: ReconstructionKeyframe?
            if shouldConsiderKeyframe {
                newKeyframe = self.keyframeManager.consider(frame: frame, pose: pose, tier: tier)
            }

            // Fuse ARKit feature points into unified volume
            if !rawPoints.isEmpty {
                self.unifiedVolume.fuseARKitFeatures(
                    rawPoints,
                    cameraPosition: pose.position,
                    colorLookup: { [weak self] p in self?.keyframeManager.bestColor(at: p) },
                    maxVoxels: maxVoxels
                )
            }

            // Fuse ARPlaneAnchor surfaces (walls, floors, tables)
            if !trackedPlanes.isEmpty {
                self.unifiedVolume.fusePlanes(
                    trackedPlanes,
                    colorLookup: { [weak self] p, n in self?.keyframeManager.bestColor(at: p, normal: n) },
                    maxVoxels: maxVoxels
                )
            }

            // 3. BACKGROUND PRIORITY: Multi-View Stereo triangulation on new keyframes
            if let kf = newKeyframe {
                let neighbors = self.keyframeManager.covisibleNeighbors(for: kf, maxCount: 2)
                if !neighbors.isEmpty {
                    self.dispatchMVS(target: kf, neighbors: neighbors, tier: tier)
                }

                // Optional Core ML Monocular AI Depth (only runs if a Core ML model is bundled)
                if self.depthEstimator.status.isAvailable {
                    let anchors = !rawPoints.isEmpty ? rawPoints : self.unifiedVolume.previewPoints(limit: 120).map(\.position)
                    self.dispatchAIDepth(
                        pixelBuffer: frame.capturedImage,
                        keyframe: kf,
                        anchors: anchors,
                        tier: tier,
                        timestamp: frame.timestamp
                    )
                }
            }

            // Incremental dirty-chunk remeshing for live 3D preview (works on iPhone 15!)
            if shouldRebuildMesh {
                self.dispatchLiveMeshRebuild(lidarTris: lidarTris, tier: tier)
            }

            // Publish throttled HUD stats to Main thread
            if shouldPublishHUD {
                let voxelCount = self.unifiedVolume.totalVoxelCount
                let kfs = self.keyframeManager.keyframes.count
                let chunks = self.unifiedVolume.chunkCount
                let mvsPts = self.totalMVSPoints
                let previewPts = self.unifiedVolume.previewPoints(limit: 1_500)

                DispatchQueue.main.async {
                    self.pointCount = voxelCount
                    self.keyframeCount = kfs
                    self.chunkCount = chunks
                    self.mvsPointCount = mvsPts
                    self.coverage = coverageSnapshot
                    if !previewPts.isEmpty {
                        self.overlayPoints = previewPts
                    }
                    self.underObservedCells = underObsSnapshot
                }
            }
        }
    }

    // MARK: - Background MVS & AI Depth dispatch (non-blocking with backpressure)

    private func dispatchMVS(
        target: ReconstructionKeyframe,
        neighbors: [ReconstructionKeyframe],
        tier: ReconstructionQualityTier
    ) {
        workLock.lock()
        guard !mvsInFlight else {
            workLock.unlock()
            return
        }
        mvsInFlight = true
        workLock.unlock()

        ReconstructionQueues.refinement.async { [weak self] in
            guard let self else { return }
            defer {
                self.workLock.lock()
                self.mvsInFlight = false
                self.workLock.unlock()
            }

            let observations = self.mvsEngine.reconstruct(
                target: target,
                neighbors: neighbors,
                featureBudget: tier.mvsFeatureBudget
            )
            guard !observations.isEmpty else { return }

            ReconstructionQueues.fusion.async { [weak self] in
                guard let self else { return }
                self.unifiedVolume.fuseMVSObservations(observations, maxVoxels: tier.maxVolumeVoxels)
                self.totalMVSPoints += observations.count
            }
        }
    }

    private func dispatchAIDepth(
        pixelBuffer: CVPixelBuffer,
        keyframe: ReconstructionKeyframe,
        anchors: [SIMD3<Float>],
        tier: ReconstructionQualityTier,
        timestamp: TimeInterval
    ) {
        workLock.lock()
        guard !depthInFlight else {
            workLock.unlock()
            return
        }
        depthInFlight = true
        workLock.unlock()

        ReconstructionQueues.refinement.async { [weak self] in
            guard let self else { return }
            defer {
                self.workLock.lock()
                self.depthInFlight = false
                self.workLock.unlock()
            }

            guard let estimated = self.depthEstimator.estimateDepth(
                pixelBuffer: pixelBuffer,
                keyframe: keyframe,
                metricAnchors: anchors,
                tier: tier,
                timestamp: timestamp
            ) else { return }

            let points = self.metalPipeline.filterAndBackproject(
                depths: estimated.metricDepths,
                confidence: estimated.confidence,
                width: estimated.width,
                height: estimated.height,
                keyframe: keyframe,
                strideStep: 3,
                minConfidence: 0.35
            )
            guard !points.isEmpty else { return }

            ReconstructionQueues.fusion.async { [weak self] in
                guard let self else { return }
                self.aiDepthUsedInSession = true
                self.keyframeManager.attachDepth(
                    toKeyframeID: keyframe.id,
                    width: estimated.width,
                    height: estimated.height,
                    depths: estimated.metricDepths,
                    confidence: estimated.confidence
                )
                self.unifiedVolume.fuseEstimatedDepth(
                    points,
                    keyframe: keyframe,
                    maxVoxels: tier.maxVolumeVoxels
                )
            }
        }
    }

    private func dispatchLiveMeshRebuild(lidarTris: Int, tier: ReconstructionQualityTier) {
        let now = ProcessInfo.processInfo.systemUptime
        guard now - lastLiveMeshPublish >= tier.liveMeshInterval else { return }

        workLock.lock()
        guard !meshRebuildInFlight else {
            workLock.unlock()
            return
        }
        meshRebuildInFlight = true
        workLock.unlock()

        lastLiveMeshPublish = now
        defer {
            workLock.lock()
            meshRebuildInFlight = false
            workLock.unlock()
        }

        // Incremental dirty chunk remeshing (4-8 chunks per tick keeps frame pacing smooth)
        unifiedVolume.rebuildDirtyChunks(maxChunksPerPass: 6)
        let sample = unifiedVolume.liveMeshSample(maxTriangles: tier.liveMeshTriangleBudget)
        guard !sample.positions.isEmpty else { return }

        let triCount = sample.positions.count / 9
        liveMeshVersion += 1
        let version = liveMeshVersion

        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.triangleCount = max(triCount, lidarTris)
            self.surfaceCount = self.triangleCount
            self.liveMesh = MeshSample(
                positions: sample.positions,
                colors: sample.colors,
                confidences: sample.confidences,
                version: version
            )
        }
    }

    // MARK: - Tracking state & interruption recovery (never resets world map)

    func session(_ session: ARSession, cameraDidChangeTrackingState camera: ARCamera) {
        let q = TrackingQuality.from(camera.trackingState)
        DispatchQueue.main.async {
            self.statusLabel = q.label
            self.trackingReady = q.isReliableForFusion
            self.trackingGuidance = q.guidanceHint
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        DispatchQueue.main.async {
            self.trackingReady = false
            self.statusLabel = "Camera error"
            self.trackingGuidance = error.localizedDescription
        }
    }

    func sessionWasInterrupted(_ session: ARSession) {
        slamTracker.markInterrupted()
        DispatchQueue.main.async {
            self.trackingReady = false
            self.statusLabel = "Paused"
            self.trackingGuidance = "Session interrupted — existing geometry is preserved"
        }
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        slamTracker.markInterruptionEnded()
        DispatchQueue.main.async {
            self.statusLabel = "Relocalizing"
            self.trackingGuidance = "Return to a scanned area to resume tracking"
        }
    }
}
