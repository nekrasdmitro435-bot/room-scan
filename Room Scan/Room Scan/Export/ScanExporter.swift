//
//  ScanExporter.swift
//  Room Scan
//
//  Writes a finished scan as files that other 3D tools can open: OBJ (with
//  MTL and camera photos when there are textures), PLY points, USDZ for AR
//  Quick Look, and a JSON record of the capture.
//

import SwiftUI
import UIKit

enum ScanExporter {

    enum ExportError: Error, LocalizedError {
        case empty
        case usdzNotEnoughGeometry
        case writeFailed

        var errorDescription: String? {
            switch self {
            case .empty:
                return "This scan has no geometry to export."
            case .usdzNotEnoughGeometry:
                return "The mesh is too small to export as USDZ. Try the OBJ or the point cloud."
            case .writeFailed:
                return "The files couldn't be written."
            }
        }
    }

    static func write(_ snapshot: ScanSnapshot) throws -> [URL] {
        guard snapshot.hasMesh || snapshot.hasPoints else { throw ExportError.empty }

        let stamp = Self.stamp()
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("RoomScan-\(stamp)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)

        var urls: [URL] = []

        if snapshot.hasMesh {
            let objURL = folder.appendingPathComponent("RoomScan-\(stamp).obj")
            let objText = obj(snapshot, stamp: stamp)
            try objText.write(to: objURL, atomically: true, encoding: .utf8)
            urls.append(objURL)

            let mtlURL = folder.appendingPathComponent("RoomScan-\(stamp).mtl")
            try mtl(snapshot, stamp: stamp).write(to: mtlURL, atomically: true, encoding: .utf8)
            urls.append(mtlURL)

            for (index, patch) in snapshot.texturePatches.enumerated() {
                let jpegURL = folder.appendingPathComponent("RoomScan-\(stamp)-tex-\(index).jpg")
                try patch.jpeg.write(to: jpegURL, options: .atomic)
                urls.append(jpegURL)
            }

            do {
                let usdz = try USDZWriter.write(snapshot, to: folder, stamp: stamp)
                urls.append(usdz)
            } catch {
                // A tiny mesh can't become USDZ; the other formats still export.
            }
        }

        if snapshot.hasPoints {
            let url = folder.appendingPathComponent("RoomScan-\(stamp)-points.ply")
            try pointCloud(snapshot).write(to: url, atomically: true, encoding: .utf8)
            urls.append(url)
        }

        // Optional initialized Gaussian Splats PLY export (only append if write actually succeeded)
        let splats = GaussianSplattingModule.buildSplats(from: snapshot, maxCount: 12_000)
        if !splats.isEmpty {
            let splatURL = folder.appendingPathComponent("RoomScan-\(stamp)-splats.ply")
            do {
                try GaussianSplattingModule.exportSplatPLY(splats: splats, to: splatURL)
                if Self.fileIsNonEmpty(splatURL) {
                    urls.append(splatURL)
                }
            } catch {
                // Non-fatal optional format; mesh & point cloud exports still proceed.
            }
        }

        let metaURL = folder.appendingPathComponent("RoomScan-\(stamp)-meta.json")
        let metaData = try metadata(snapshot)
        try metaData.write(to: metaURL, options: .atomic)
        urls.append(metaURL)

        let validated = urls.filter { Self.fileIsNonEmpty($0) }
        guard !validated.isEmpty else { throw ExportError.writeFailed }
        return validated
    }

    private static func fileIsNonEmpty(_ url: URL) -> Bool {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? NSNumber else { return false }
        return size.intValue > 0
    }

    // MARK: - Formats

    /// OBJ with vertex colours; textured triangles are grouped per camera photo
    /// through an MTL file, plain coloured triangles share a "plain" material.
    /// Correctly tracks cumulative 1-based vertex and UV indices across all groups.
    private static func obj(_ snapshot: ScanSnapshot, stamp: String) -> String {
        var text = "# Room Scan\n"
        text += "# \(snapshot.capturedLabel) · \(snapshot.mode.title)\n"
        text += "# \(snapshot.sizeLabel)\n"
        text += "mtllib RoomScan-\(stamp).mtl\n"

        var vertexBase = 1
        var uvBase = 1

        // Plain coloured faces first (their own vertex block).
        let fallbackPositions = (!snapshot.plainPositions.isEmpty || !snapshot.texturePatches.isEmpty)
            ? snapshot.plainPositions
            : snapshot.meshPositions
        let fallbackColors = (!snapshot.plainPositions.isEmpty || !snapshot.texturePatches.isEmpty)
            ? snapshot.plainColors
            : snapshot.meshColors

        if !fallbackPositions.isEmpty {
            text += "g plain_mesh\n"
            text += "usemtl plain\n"
            text.reserveCapacity(fallbackPositions.count * 4)
            var index = 0
            while index + 2 < fallbackPositions.count {
                let x = fallbackPositions[index]
                let y = fallbackPositions[index + 1]
                let z = fallbackPositions[index + 2]
                let r = index < fallbackColors.count ? min(max(fallbackColors[index], 0), 1) : 0.7
                let g = index + 1 < fallbackColors.count ? min(max(fallbackColors[index + 1], 0), 1) : 0.7
                let b = index + 2 < fallbackColors.count ? min(max(fallbackColors[index + 2], 0), 1) : 0.7
                text += String(format: "v %.4f %.4f %.4f %.3f %.3f %.3f\n", x, y, z, r, g, b)
                index += 3
            }
            let vertexCount = fallbackPositions.count / 3
            var face = 0
            while face < vertexCount / 3 {
                let a = vertexBase + face * 3
                text += "f \(a) \(a + 1) \(a + 2)\n"
                face += 1
            }
            vertexBase += vertexCount
        }

        // One group per camera photo, with its own vertices and texture coordinates.
        for (patchIndex, patch) in snapshot.texturePatches.enumerated() {
            let vertexCount = patch.positions.count / 3
            let uvCount = patch.uvs.count / 2
            guard vertexCount >= 3, uvCount >= vertexCount else { continue }

            text += "g photo_\(patchIndex)\n"
            text += "usemtl photo\(patchIndex)\n"

            var index = 0
            while index + 2 < patch.positions.count {
                text += String(format: "v %.4f %.4f %.4f\n", patch.positions[index], patch.positions[index + 1], patch.positions[index + 2])
                index += 3
            }

            var uvIndex = 0
            while uvIndex + 1 < patch.uvs.count {
                text += String(format: "vt %.5f %.5f\n", patch.uvs[uvIndex], 1 - patch.uvs[uvIndex + 1])
                uvIndex += 2
            }

            var face = 0
            while face < vertexCount / 3 {
                let v0 = vertexBase + face * 3
                let t0 = uvBase + face * 3
                text += "f \(v0)/\(t0) \(v0 + 1)/\(t0 + 1) \(v0 + 2)/\(t0 + 2)\n"
                face += 1
            }
            vertexBase += vertexCount
            uvBase += uvCount
        }

        return text
    }

    private static func mtl(_ snapshot: ScanSnapshot, stamp: String) -> String {
        var text = "# Room Scan materials\n"
        text += "newmtl plain\n"
        text += "Ka 0.10 0.10 0.10\n"
        text += "Kd 0.90 0.90 0.90\n"
        text += "Ks 0.03 0.03 0.03\n"
        text += "Ns 8.0\n"
        text += "d 1.0\n"
        text += "illum 2\n"

        for (index, _) in snapshot.texturePatches.enumerated() {
            text += "newmtl photo\(index)\n"
            text += "Ka 0.30 0.30 0.30\n"
            text += "Kd 1.0 1.0 1.0\n"
            text += "map_Kd RoomScan-\(stamp)-tex-\(index).jpg\n"
            text += "d 1.0\n"
            text += "illum 2\n"
        }
        return text
    }

    private static func pointCloud(_ snapshot: ScanSnapshot) -> String {
        var text = "ply\n"
        text += "format ascii 1.0\n"
        text += "comment Room Scan \(snapshot.capturedLabel)\n"
        text += "element vertex \(snapshot.points.count)\n"
        text += "property float x\n"
        text += "property float y\n"
        text += "property float z\n"
        text += "property uchar red\n"
        text += "property uchar green\n"
        text += "property uchar blue\n"
        text += "end_header\n"

        text.reserveCapacity(snapshot.points.count * 30)
        for point in snapshot.points {
            let r = Int((min(max(point.r, 0), 1) * 255).rounded())
            let g = Int((min(max(point.g, 0), 1) * 255).rounded())
            let b = Int((min(max(point.b, 0), 1) * 255).rounded())
            text += String(format: "%.3f %.3f %.3f %d %d %d\n", point.x, point.y, point.z, r, g, b)
        }

        return text
    }

    private static func metadata(_ snapshot: ScanSnapshot) throws -> Data {
        struct Bounds: Encodable {
            let min: [Double]
            let max: [Double]
            let extent: [Double]
        }
        struct Metadata: Encodable {
            var app = "Room Scan"
            var capturedAt: String
            var mode: String
            var modeDetail: String
            var durationSeconds: Double
            var pointCount: Int
            var triangleCount: Int
            var texturedTriangles: Int
            var keyframeCount: Int
            var chunkCount: Int
            var mvsPointCount: Int
            var aiDepthUsed: Bool
            var meanConfidence: Float
            var uncertaintyMetres: Float
            var confidenceLabel: String
            var surfaceFaces: [String: Int]
            var detectedFurniture: [String]
            var bounds: Bounds
            var sizeLabel: String
        }

        let analysis = EnvironmentAnalyzer.analyze(snapshot)
        let facesByCategory: [String: Int] = [
            "floor": snapshot.categoryFaces[.floor] ?? 0,
            "wall": snapshot.categoryFaces[.wall] ?? 0,
            "ceiling": snapshot.categoryFaces[.ceiling] ?? 0,
            "table": snapshot.categoryFaces[.table] ?? 0,
            "seat": snapshot.categoryFaces[.seat] ?? 0,
            "window": snapshot.categoryFaces[.window] ?? 0,
            "door": snapshot.categoryFaces[.door] ?? 0,
            "object": snapshot.categoryFaces[.object] ?? 0
        ]

        let extent = snapshot.extent
        let meta = Metadata(
            capturedAt: ISO8601DateFormatter().string(from: snapshot.createdAt),
            mode: snapshot.mode.rawValue,
            modeDetail: snapshot.mode.detail,
            durationSeconds: snapshot.duration,
            pointCount: snapshot.pointCount,
            triangleCount: snapshot.triangleCount,
            texturedTriangles: snapshot.texturePatches.reduce(0) { $0 + ($1.positions.count / 9) },
            keyframeCount: snapshot.keyframeCount,
            chunkCount: snapshot.chunkCount,
            mvsPointCount: snapshot.mvsPointCount,
            aiDepthUsed: snapshot.aiDepthUsed,
            meanConfidence: snapshot.meanConfidence,
            uncertaintyMetres: analysis.uncertaintyMetres,
            confidenceLabel: analysis.confidenceLabel,
            surfaceFaces: facesByCategory,
            detectedFurniture: analysis.detectedFurniture.map(\.label),
            bounds: Bounds(
                min: [Double(snapshot.minBound.x), Double(snapshot.minBound.y), Double(snapshot.minBound.z)],
                max: [Double(snapshot.maxBound.x), Double(snapshot.maxBound.y), Double(snapshot.maxBound.z)],
                extent: [Double(extent.x), Double(extent.y), Double(extent.z)]
            ),
            sizeLabel: snapshot.sizeLabel
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(meta)
    }

    private static func stamp() -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd-HHmm"
        return formatter.string(from: Date())
    }
}

// MARK: - Share sheet

struct SharePayload: Identifiable {
    let id = UUID()
    let items: [URL]
}

struct ActivityView: UIViewControllerRepresentable {

    let items: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }

    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}