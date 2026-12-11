//
//  ScanThumbnail.swift
//  Room Scan
//
//  Draws a small top-down preview of a reconstruction for the library cards.
//  CoreGraphics rather than SceneKit, so thumbnails render fast and safely.
//

import Foundation
import UIKit
import simd

enum ScanThumbnail {

    static func image(
        _ snapshot: ScanSnapshot,
        size: CGSize = CGSize(width: 176, height: 176),
        maxSamples: Int = 5_000
    ) -> UIImage? {
        guard let jpeg = jpegData(snapshot, size: size, maxSamples: maxSamples) else { return nil }
        return UIImage(data: jpeg)
    }

    static func jpegData(
        _ snapshot: ScanSnapshot,
        size: CGSize = CGSize(width: 176, height: 176),
        maxSamples: Int = 5_000
    ) -> Data? {
        var samples: [(position: SIMD2<Float>, color: SIMD3<Float>)] = []
        samples.reserveCapacity(maxSamples)

        if !snapshot.points.isEmpty {
            let source = snapshot.points
            let step = max(1, source.count / maxSamples)
            var index = 0
            while index < source.count {
                let point = source[index]
                samples.append((SIMD2<Float>(point.x, point.z), point.color))
                index += step
            }
        } else if snapshot.meshPositions.count >= 3 {
            let vertexCount = snapshot.meshPositions.count / 3
            let step = max(1, vertexCount / maxSamples)
            var index = 0
            while index + 2 < snapshot.meshPositions.count {
                samples.append((
                    SIMD2<Float>(snapshot.meshPositions[index], snapshot.meshPositions[index + 2]),
                    SIMD3<Float>(
                        snapshot.meshColors[index],
                        snapshot.meshColors[index + 1],
                        snapshot.meshColors[index + 2]
                    )
                ))
                index += step * 3
            }
        }

        guard !samples.isEmpty else { return nil }

        var low = SIMD2<Float>(repeating: .greatestFiniteMagnitude)
        var high = SIMD2<Float>(repeating: -.greatestFiniteMagnitude)
        for sample in samples {
            low = simd_min(low, sample.position)
            high = simd_max(high, sample.position)
        }
        let span = simd_max(high - low, SIMD2<Float>(0.05, 0.05))
        // Square top-down window, so the plan keeps the room's proportions.
        let side = max(span.x, span.y)
        let center = (low + high) * 0.5

        let format = UIGraphicsImageRendererFormat.default()
        format.opaque = true
        let renderer = UIGraphicsImageRenderer(size: size, format: format)

        let image = renderer.image { context in
            let rect = CGRect(origin: .zero, size: size)
            UIColor(red: 0.07, green: 0.10, blue: 0.15, alpha: 1).setFill()
            context.fill(rect)

            let scale = min(size.width, size.height) / CGFloat(side) * 0.88

            func toPixel(_ position: SIMD2<Float>) -> CGPoint {
                let x = (CGFloat(position.x - center.x) * scale) + size.width * 0.5
                let z = (CGFloat(position.y - center.y) * scale) + size.height * 0.5
                return CGPoint(x: x, y: z)
            }

            for sample in samples {
                let point = toPixel(sample.position)
                let color = UIColor(
                    red: CGFloat(min(max(sample.color.x, 0.04), 0.99)),
                    green: CGFloat(min(max(sample.color.y, 0.04), 0.99)),
                    blue: CGFloat(min(max(sample.color.z, 0.04), 0.99)),
                    alpha: 0.62
                )
                color.setFill()
                let dot = CGRect(x: point.x - 0.9, y: point.y - 0.9, width: 1.8, height: 1.8)
                context.fill(dot)
            }

            // Reference outline around the footprint.
            let foot = CGRect(
                x: toPixel(SIMD2<Float>(low.x, low.y)).x,
                y: toPixel(SIMD2<Float>(low.x, low.y)).y,
                width: CGFloat(span.x) * scale,
                height: CGFloat(span.y) * scale
            )
            UIColor(red: 0.18, green: 0.85, blue: 0.96, alpha: 1).withAlphaComponent(0.35).setStroke()
            let border = UIBezierPath(rect: foot)
            border.lineWidth = 0.7
            border.stroke()
        }

        return image.jpegData(compressionQuality: 0.72)
    }
}