//
//  GaussianSplattingModule.swift
//  Room Scan
//
//  Optional Gaussian Splatting representation & capture export for iPhone 15.
//
//  Architectural rationale for A16 Bionic (6 GB RAM):
//  - Continuous full-scene 3DGS differentiable optimization during live ARKit scanning
//    exceeds mobile GPU memory & thermal budgets.
//  - Instead, this module cleanly separates capture from training and offers:
//    1. On-device Surfel-to-Gaussian Splat initialization (position, tangent-aligned
//       anisotropic scale, orientation quaternion, SH DC color, opacity) for optional
//       splat visualization and standard 3DGS `.ply` export.
//    2. Capture-ready NeRF/3DGS dataset export (`transforms.json` + sharp keyframe
//       images) for offline desktop or cloud-based 3DGS training.
//  - The geometric mesh pipeline remains 100% independent even if splats are disabled.
//

import Foundation
import SceneKit
import UIKit
import simd

// MARK: - Gaussian Splat primitive

struct GaussianSplat: Codable {
    let position: SIMD3<Float>
    let normal: SIMD3<Float>
    let scale: SIMD3<Float>      // anisotropic tangent/normal radii in metres
    let color: SIMD3<Float>      // linear RGB [0, 1]
    let opacity: Float           // [0, 1]
}

// MARK: - Gaussian Splatting Module

enum GaussianSplattingModule {

    /// Hardware feasibility cap on iPhone 15 for interactive SceneKit/Metal preview.
    static let maxPreviewSplats = 16_000

    /// Generates an initialized Gaussian Splat set from a reconstructed `ScanSnapshot`
    /// (oriented surfels aligned to local mesh/point geometry).
    static func buildSplats(from snapshot: ScanSnapshot, maxCount: Int = maxPreviewSplats) -> [GaussianSplat] {
        var splats: [GaussianSplat] = []

        let triCount = snapshot.meshPositions.count / 9
        if triCount > 0 {
            let step = max(1, triCount / max(maxCount, 1))
            splats.reserveCapacity(min(triCount, maxCount))

            var t = 0
            while t < triCount && splats.count < maxCount {
                let base = t * 9
                let a = SIMD3<Float>(snapshot.meshPositions[base], snapshot.meshPositions[base + 1], snapshot.meshPositions[base + 2])
                let b = SIMD3<Float>(snapshot.meshPositions[base + 3], snapshot.meshPositions[base + 4], snapshot.meshPositions[base + 5])
                let c = SIMD3<Float>(snapshot.meshPositions[base + 6], snapshot.meshPositions[base + 7], snapshot.meshPositions[base + 8])
                let centroid = (a + b + c) / 3.0

                var n = simd_cross(b - a, c - a)
                let area2 = simd_length(n)
                if area2 > 1e-6 {
                    n /= area2
                    let radius = min(max(sqrt(area2 * 0.5) * 0.85, 0.015), 0.12)
                    let col: SIMD3<Float>
                    if base + 8 < snapshot.meshColors.count {
                        let r = (snapshot.meshColors[base] + snapshot.meshColors[base + 3] + snapshot.meshColors[base + 6]) / 3.0
                        let g = (snapshot.meshColors[base + 1] + snapshot.meshColors[base + 4] + snapshot.meshColors[base + 7]) / 3.0
                        let bl = (snapshot.meshColors[base + 2] + snapshot.meshColors[base + 5] + snapshot.meshColors[base + 8]) / 3.0
                        col = SIMD3<Float>(r, g, bl)
                    } else {
                        col = Palette.color(for: centroid)
                    }

                    splats.append(GaussianSplat(
                        position: centroid,
                        normal: n,
                        scale: SIMD3<Float>(radius, radius, radius * 0.22),
                        color: simd_clamp(col, SIMD3<Float>(repeating: 0.02), SIMD3<Float>(repeating: 1.0)),
                        opacity: 0.88
                    ))
                }
                t += step
            }
            return splats
        }

        // Fallback to point cloud surfels when no mesh exists
        let pts = snapshot.points
        guard !pts.isEmpty else { return [] }
        let step = max(1, pts.count / max(maxCount, 1))
        splats.reserveCapacity(min(pts.count, maxCount))
        var idx = 0
        while idx < pts.count && splats.count < maxCount {
            let p = pts[idx]
            splats.append(GaussianSplat(
                position: p.position,
                normal: SIMD3<Float>(0, 1, 0),
                scale: SIMD3<Float>(0.032, 0.032, 0.032),
                color: p.color,
                opacity: 0.82
            ))
            idx += step
        }
        return splats
    }

    /// Builds a lightweight SceneKit geometry of camera-aligned soft-radial Gaussian disks
    /// for optional mobile preview without blowing the iPhone 15 GPU memory budget.
    static func previewGeometry(splats: [GaussianSplat], maxRendered: Int = 7_500) -> SCNGeometry? {
        guard !splats.isEmpty else { return nil }
        let step = max(1, splats.count / max(maxRendered, 1))

        var vertices: [SCNVector3] = []
        var uvs: [CGPoint] = []
        var colors: [Float] = []

        let count = min(splats.count, maxRendered)
        vertices.reserveCapacity(count * 6)
        uvs.reserveCapacity(count * 6)
        colors.reserveCapacity(count * 18)

        var idx = 0
        while idx < splats.count && (vertices.count / 6) < maxRendered {
            let s = splats[idx]
            let n = simd_length(s.normal) > 1e-4 ? simd_normalize(s.normal) : SIMD3<Float>(0, 1, 0)
            let ref = abs(n.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
            let t1 = simd_normalize(simd_cross(n, ref)) * s.scale.x
            let t2 = simd_normalize(simd_cross(n, t1)) * s.scale.y

            let p0 = s.position - t1 - t2
            let p1 = s.position + t1 - t2
            let p2 = s.position + t1 + t2
            let p3 = s.position - t1 + t2

            let quadVerts = [p0, p1, p2, p0, p2, p3]
            let quadUVs = [
                CGPoint(x: 0, y: 0), CGPoint(x: 1, y: 0), CGPoint(x: 1, y: 1),
                CGPoint(x: 0, y: 0), CGPoint(x: 1, y: 1), CGPoint(x: 0, y: 1)
            ]

            for v in quadVerts {
                vertices.append(SCNVector3(v.x, v.y, v.z))
                colors.append(s.color.x)
                colors.append(s.color.y)
                colors.append(s.color.z)
            }
            uvs.append(contentsOf: quadUVs)
            idx += step
        }

        let vCount = vertices.count
        guard vCount >= 6 else { return nil }

        let vSource = SCNGeometrySource(vertices: vertices)
        let uvSource = SCNGeometrySource(textureCoordinates: uvs)
        let colorData = colors.withUnsafeBytes { Data($0) }
        let cSource = SCNGeometrySource(
            data: colorData,
            semantic: .color,
            vectorCount: vCount,
            usesFloatComponents: true,
            componentsPerVector: 3,
            bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0,
            dataStride: MemoryLayout<Float>.size * 3
        )

        let indices = (0..<vCount).map { Int32($0) }
        let element = SCNGeometryElement(
            data: indices.withUnsafeBytes { Data($0) },
            primitiveType: .triangles,
            primitiveCount: vCount / 3,
            bytesPerIndex: MemoryLayout<Int32>.size
        )

        let geometry = SCNGeometry(sources: [vSource, uvSource, cSource], elements: [element])
        let mat = SCNMaterial()
        mat.lightingModel = .constant
        mat.diffuse.contents = gaussianKernelImage()
        mat.transparent.contents = gaussianKernelImage()
        mat.transparencyMode = .aOne
        mat.isDoubleSided = true
        mat.writesToDepthBuffer = true
        geometry.firstMaterial = mat
        return geometry
    }

    /// Exports an ASCII 3DGS-compatible `.ply` file (with SH DC coefficients, scales,
    /// rotations, and logit opacity) that opens in SuperSplat, Polycam, or Nerfstudio.
    static func exportSplatPLY(splats: [GaussianSplat], to url: URL) throws {
        var text = "ply\n"
        text += "format ascii 1.0\n"
        text += "comment Room Scan Initialized Gaussian Splats (Surfel-Based)\n"
        text += "element vertex \(splats.count)\n"
        text += "property float x\nproperty float y\nproperty float z\n"
        text += "property float nx\nproperty float ny\nproperty float nz\n"
        text += "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        text += "property float opacity\n"
        text += "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        text += "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        text += "end_header\n"

        let c0: Float = 0.28209479177387814
        text.reserveCapacity(splats.count * 120)

        for s in splats {
            let f0 = (s.color.x - 0.5) / c0
            let f1 = (s.color.y - 0.5) / c0
            let f2 = (s.color.z - 0.5) / c0
            let p = min(max(s.opacity, 0.01), 0.99)
            let logit = log(p / (1.0 - p))
            let sx = log(max(s.scale.x, 1e-4))
            let sy = log(max(s.scale.y, 1e-4))
            let sz = log(max(s.scale.z, 1e-4))
            let q = quaternionAligningZ(to: s.normal)

            text += String(
                format: "%.4f %.4f %.4f %.3f %.3f %.3f %.4f %.4f %.4f %.3f %.3f %.3f %.3f %.4f %.4f %.4f %.4f\n",
                s.position.x, s.position.y, s.position.z,
                s.normal.x, s.normal.y, s.normal.z,
                f0, f1, f2, logit,
                sx, sy, sz,
                q.real, q.imag.x, q.imag.y, q.imag.z
            )
        }

        try text.write(to: url, atomically: true, encoding: .utf8)
    }

    /// Exports a NeRF / 3DGS-compatible `transforms.json` + keyframe images bundle
    /// for offline desktop or cloud-based 3D Gaussian Splatting training.
    static func exportTrainingDataset(
        keyframes: [ReconstructionKeyframe],
        to folder: URL
    ) throws -> URL? {
        guard !keyframes.isEmpty else { return nil }
        let datasetDir = folder.appendingPathComponent("3DGS_Dataset", isDirectory: true)
        let imagesDir = datasetDir.appendingPathComponent("images", isDirectory: true)
        try FileManager.default.createDirectory(at: imagesDir, withIntermediateDirectories: true)

        struct FrameEntry: Encodable {
            let file_path: String
            let sharpness: Float
            let transform_matrix: [[Float]]
        }
        struct TransformsFile: Encodable {
            let fl_x: Float
            let fl_y: Float
            let cx: Float
            let cy: Float
            let w: Int
            let h: Int
            let frames: [FrameEntry]
        }

        var entries: [FrameEntry] = []
        for (i, kf) in keyframes.enumerated() {
            let filename = String(format: "frame_%04d.jpg", i)
            let imgURL = imagesDir.appendingPathComponent(filename)
            try kf.jpeg.write(to: imgURL, options: .atomic)

            let m = kf.cameraToWorld
            let matrix: [[Float]] = [
                [m.columns.0.x, m.columns.1.x, m.columns.2.x, m.columns.3.x],
                [m.columns.0.y, m.columns.1.y, m.columns.2.y, m.columns.3.y],
                [m.columns.0.z, m.columns.1.z, m.columns.2.z, m.columns.3.z],
                [m.columns.0.w, m.columns.1.w, m.columns.2.w, m.columns.3.w]
            ]
            entries.append(FrameEntry(
                file_path: "images/\(filename)",
                sharpness: kf.quality.sharpness,
                transform_matrix: matrix
            ))
        }

        let first = keyframes[0]
        let payload = TransformsFile(
            fl_x: first.fx,
            fl_y: first.fy,
            cx: first.cx,
            cy: first.cy,
            w: Int(first.fullWidth),
            h: Int(first.fullHeight),
            frames: entries
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let jsonURL = datasetDir.appendingPathComponent("transforms.json")
        try encoder.encode(payload).write(to: jsonURL, options: .atomic)
        return jsonURL
    }

    // MARK: - Helpers

    private static func quaternionAligningZ(to normal: SIMD3<Float>) -> simd_quatf {
        let zAxis = SIMD3<Float>(0, 0, 1)
        let n = simd_length(normal) > 1e-5 ? simd_normalize(normal) : zAxis
        let dot = simd_dot(zAxis, n)
        if dot > 0.9999 { return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1) }
        if dot < -0.9999 { return simd_quatf(angle: .pi, axis: SIMD3<Float>(1, 0, 0)) }
        let axis = simd_normalize(simd_cross(zAxis, n))
        return simd_quatf(angle: acos(min(max(dot, -1), 1)), axis: axis)
    }

    private static func gaussianKernelImage() -> UIImage {
        let size = CGSize(width: 64, height: 64)
        let fmt = UIGraphicsImageRendererFormat.default()
        fmt.opaque = false
        return UIGraphicsImageRenderer(size: size, format: fmt).image { ctx in
            let cg = ctx.cgContext
            let space = CGColorSpaceCreateDeviceRGB()
            let colors = [
                UIColor.white.withAlphaComponent(1.0).cgColor,
                UIColor.white.withAlphaComponent(0.65).cgColor,
                UIColor.white.withAlphaComponent(0.0).cgColor
            ] as CFArray
            guard let grad = CGGradient(colorsSpace: space, colors: colors, locations: [0.0, 0.45, 1.0]) else { return }
            let center = CGPoint(x: 32, y: 32)
            cg.drawRadialGradient(grad, startCenter: center, startRadius: 0, endCenter: center, endRadius: 32, options: [])
        }
    }
}
