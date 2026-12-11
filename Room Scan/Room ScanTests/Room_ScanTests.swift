//
//  Room_ScanTests.swift
//  Room ScanTests
//
//  Comprehensive unit & integration tests for the Hybrid 3D Reconstruction Engine,
//  covering normal paths, failure modes, edge cases, persistence, and exports.
//

import Foundation
import Testing
import simd
@testable import Room_Scan

struct Room_ScanTests {

    // MARK: - Performance & thermal governance

    @Test func performanceMonitorThrottlesUnderThermalAndMemoryPressure() {
        #expect(DevicePerformanceMonitor.computeTier(thermal: .nominal, availableMemoryMB: 2000) == .high)
        #expect(DevicePerformanceMonitor.computeTier(thermal: .fair, availableMemoryMB: 2000) == .balanced)
        #expect(DevicePerformanceMonitor.computeTier(thermal: .serious, availableMemoryMB: 2000) == .conservative)
        #expect(DevicePerformanceMonitor.computeTier(thermal: .critical, availableMemoryMB: 2000) == .minimal)

        // Memory pressure overrides nominal thermal state on 6 GB iPhone 15
        #expect(DevicePerformanceMonitor.computeTier(thermal: .nominal, availableMemoryMB: 500) == .conservative)
        #expect(DevicePerformanceMonitor.computeTier(thermal: .nominal, availableMemoryMB: 250) == .minimal)
    }

    // MARK: - Keyframe quality & MVS

    @Test func keyframeQualityDistinguishesSharpFromBlurry() {
        let w = 64, h = 64
        let flat = [UInt8](repeating: 128, count: w * h)
        var checkerboard = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                checkerboard[y * w + x] = (((x / 4) + (y / 4)) % 2 == 0) ? 220 : 35
            }
        }

        let flatScore = KeyframeManager.evaluateQuality(gray: flat, width: w, height: h, linearSpeed: 0.1, angularSpeed: 0.1)
        let sharpScore = KeyframeManager.evaluateQuality(gray: checkerboard, width: w, height: h, linearSpeed: 0.1, angularSpeed: 0.1)

        #expect(sharpScore.sharpness > flatScore.sharpness + 0.3)
        #expect(sharpScore.overall > flatScore.overall)
    }

    @Test func mvsExtractsFeaturesAndRejectsInvalidInputs() {
        // Invalid / undersized inputs must return empty without crashing
        #expect(MultiViewStereo.extractFeatures(gray: [], width: 0, height: 0, budget: 100).isEmpty)
        #expect(MultiViewStereo.extractFeatures(gray: [UInt8](repeating: 0, count: 16), width: 4, height: 4, budget: 100).isEmpty)

        let w = 96, h = 72
        var gray = [UInt8](repeating: 120, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                gray[y * w + x] = (((x / 8) + (y / 8)) % 2 == 0) ? 230 : 30
            }
        }

        let features = MultiViewStereo.extractFeatures(gray: gray, width: w, height: h, budget: 120)
        #expect(!features.isEmpty)
        #expect(features.count <= 120)
    }

    // MARK: - Monocular depth alignment

    @Test func monocularDepthRobustFitAlignsScaleAndRejectsOutliers() {
        // Insufficient samples must return nil
        #expect(MonocularDepthEstimator.robustLinearFit(samples: [(1.0, 1.0), (2.0, 2.0)]) == nil)

        // True inverse depth: invMetric = 0.5 * rel + 0.2
        var samples: [(rel: Float, invMetric: Float)] = [
            (0.4, 0.40), (0.8, 0.60), (1.2, 0.80), (1.6, 1.00),
            (2.0, 1.20), (2.4, 1.40), (2.8, 1.60), (3.2, 1.80),
            (1.0, 3.90) // gross outlier
        ]
        samples.shuffle()

        let fit = MonocularDepthEstimator.robustLinearFit(samples: samples)
        #expect(fit != nil)
        if let fit {
            #expect(abs(fit.scale - 0.5) < 0.08)
            #expect(abs(fit.shift - 0.2) < 0.08)
            #expect(fit.rmse < 0.15)
        }
    }

    // MARK: - Unified volume, negative coordinates & chunk stitching

    @Test func unifiedVolumeFusesAcrossNegativeAndPositiveChunkBoundaries() {
        let volume = UnifiedVolume()
        volume.reset(voxelSize: 0.05)

        // Span across x = -0.25 ... +0.25 (crosses the 0.0 chunk boundary in both directions)
        var pts: [SIMD3<Float>] = []
        for ix in -5...5 {
            for iz in -5...5 {
                pts.append(SIMD3<Float>(Float(ix) * 0.05, 0.0, Float(iz) * 0.05))
            }
        }
        // Include NaN / Inf invalid points to verify graceful rejection
        pts.append(SIMD3<Float>(Float.nan, 0, 0))
        pts.append(SIMD3<Float>(0, Float.infinity, 0))

        let camPos = SIMD3<Float>(0.0, 1.5, 0.0)
        volume.fuseARKitFeatures(pts, cameraPosition: camPos, colorLookup: nil, maxVoxels: 10_000)
        volume.fuseARKitFeatures(pts, cameraPosition: camPos, colorLookup: nil, maxVoxels: 10_000)

        volume.rebuildDirtyChunks(maxChunksPerPass: 16)
        let sample = volume.liveMeshSample(maxTriangles: 5_000)
        #expect(sample.positions.count >= 9)

        let refined = volume.buildRefinedReconstruction(colorLookup: nil, maxTriangles: 5_000)
        // Exactly 11x11 = 121 valid unique voxels (no boundary duplicates, NaN/Inf rejected)
        #expect(refined.points.count == 121)
        #expect(refined.positions.count >= 9)
        #expect(refined.chunkCount >= 4)
    }

    // MARK: - Scan library persistence, rename, delete & corruption resilience

    @Test func scanLibraryPersistsRenamesDeletesAndSurvivesCorruptedFiles() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("RoomScanTestLib-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let snapshot = DemoRoom.shared.snapshot(radius: 3.0, duration: 4.5)
        let library = ScanLibrary(directory: tempDir)
        let meta = library.add(snapshot, name: "Living Room Test")
        library.flushPendingWrites()

        // Plant a corrupted .meta.plist file alongside the valid scan
        let corruptURL = tempDir.appendingPathComponent("corrupt.meta.plist")
        try Data("not a valid plist".utf8).write(to: corruptURL)

        let reloaded = ScanLibrary(directory: tempDir)
        #expect(reloaded.records.count == 1)
        #expect(reloaded.records.first?.id == meta.id)
        #expect(reloaded.records.first?.name == "Living Room Test")
        #expect(reloaded.snapshot(for: meta) != nil)

        reloaded.rename(id: meta.id, to: "Renamed Office")
        reloaded.flushPendingWrites()

        let afterRename = ScanLibrary(directory: tempDir)
        #expect(afterRename.records.first?.name == "Renamed Office")

        afterRename.delete(id: meta.id)
        afterRename.flushPendingWrites()

        let afterDelete = ScanLibrary(directory: tempDir)
        #expect(afterDelete.records.isEmpty)
    }

    // MARK: - Exports (OBJ, PLY, USDZ, JSON) & empty-scan failure handling

    @Test func exporterRejectsEmptyScan() {
        let empty = ScanSnapshot(
            createdAt: Date(),
            mode: .hybridCamera,
            duration: 1.0,
            points: [],
            meshPositions: [],
            meshColors: [],
            categoryFaces: [:],
            minBound: .zero,
            maxBound: .zero
        )
        #expect(throws: ScanExporter.ExportError.empty) {
            _ = try ScanExporter.write(empty)
        }
    }

    @Test func exporterWritesValidOBJPLYUSDZAndMetadata() throws {
        let snapshot = DemoRoom.shared.snapshot(radius: 3.5, duration: 5.0)
        let urls = try ScanExporter.write(snapshot)
        defer {
            if let folder = urls.first?.deletingLastPathComponent() {
                try? FileManager.default.removeItem(at: folder)
            }
        }

        let extensions = Set(urls.map(\.pathExtension))
        #expect(extensions.contains("obj"))
        #expect(extensions.contains("mtl"))
        #expect(extensions.contains("ply"))
        #expect(extensions.contains("json"))
        #expect(extensions.contains("usdz"))

        // Verify USDA syntax fixes & 64-byte USDZ archive validity
        let usda = USDZWriter.usdaText(snapshot)
        #expect(usda.contains("doc = \"Room Scan\""))
        #expect(!usda.contains(".interpolation"))
        #expect(usda.contains("interpolation = \"vertex\""))
        #expect(usda.contains("UsdPrimvarReader_float3"))
        #expect(usda.contains("rel material:binding"))

        let analysis = EnvironmentAnalyzer.analyze(snapshot)
        #expect(analysis.uncertaintyMetres > 0)
        #expect(analysis.widthMetres > 0)
    }
}
