//
//  StageKit.swift
//  Room Scan
//
//  Shared bits of the 3D stage: camera, lights, floor grid and glow.
//

import SceneKit
import UIKit
import simd

enum StageKit {

    static let ink = UIColor(red: 0.012, green: 0.020, blue: 0.046, alpha: 1)
    static let cyan = UIColor(red: 0.18, green: 0.85, blue: 0.96, alpha: 1)
    static let violet = UIColor(red: 0.58, green: 0.43, blue: 0.99, alpha: 1)

    // MARK: - Camera

    static func camera(fieldOfView: CGFloat = 55) -> SCNCamera {
        let camera = SCNCamera()
        camera.fieldOfView = fieldOfView
        camera.zNear = 0.02
        camera.zFar = 200
        camera.wantsHDR = true
        camera.bloomIntensity = 0.7
        camera.bloomThreshold = 0.55
        camera.bloomBlurRadius = 12
        camera.saturation = 1.05
        camera.contrast = 1.02
        return camera
    }

    /// The camera distance that fits a model of the given bounds in a portrait view.
    static func distance(for bounds: Bounds3, fieldOfView: CGFloat = 55) -> Float {
        let diagonal = Float(Swift.max(bounds.diagonal, 0.3))
        let base = diagonal * 1.55 + 0.45
        let wide = Float(55 / Swift.max(fieldOfView, 20))
        return Swift.max(base * wide, 1.2)
    }

    // MARK: - Lights

    static func lights() -> [SCNNode] {
        let ambient = SCNLight()
        ambient.type = .ambient
        ambient.intensity = 420
        ambient.color = UIColor(red: 0.64, green: 0.70, blue: 0.90, alpha: 1)
        let ambientNode = SCNNode()
        ambientNode.light = ambient

        let key = SCNLight()
        key.type = .directional
        key.intensity = 900
        key.color = UIColor(red: 1.0, green: 0.97, blue: 0.93, alpha: 1)
        key.castsShadow = false
        let keyNode = SCNNode()
        keyNode.light = key
        keyNode.eulerAngles = SCNVector3(-0.85, 0.6, 0)

        let rim = SCNLight()
        rim.type = .directional
        rim.intensity = 750
        rim.color = UIColor(red: 0.40, green: 0.76, blue: 1.0, alpha: 1)
        rim.castsShadow = false
        let rimNode = SCNNode()
        rimNode.light = rim
        rimNode.eulerAngles = SCNVector3(-0.22, -2.3, 0)

        let fill = SCNLight()
        fill.type = .directional
        fill.intensity = 320
        fill.color = UIColor(red: 0.72, green: 0.50, blue: 1.0, alpha: 1)
        fill.castsShadow = false
        let fillNode = SCNNode()
        fillNode.light = fill
        fillNode.eulerAngles = SCNVector3(-0.10, 2.4, 0)

        return [ambientNode, keyNode, rimNode, fillNode]
    }

    // MARK: - Floor

    static func grid(extent: Float, spacing: Float) -> SCNNode {
        var vertices: [SCNVector3] = []
        let half = extent / 2
        var offset = -half
        while offset <= half + 0.0001 {
            vertices.append(SCNVector3(offset, 0, -half))
            vertices.append(SCNVector3(offset, 0, half))
            vertices.append(SCNVector3(-half, 0, offset))
            vertices.append(SCNVector3(half, 0, offset))
            offset += spacing
        }

        let source = SCNGeometrySource(vertices: vertices)
        var indices: [Int32] = []
        indices.reserveCapacity(vertices.count)
        for index in 0..<vertices.count {
            indices.append(Int32(index))
        }
        let data = indices.withUnsafeBytes { Data($0) }
        let element = SCNGeometryElement(
            data: data,
            primitiveType: .line,
            primitiveCount: vertices.count / 2,
            bytesPerIndex: MemoryLayout<Int32>.size
        )
        let geometry = SCNGeometry(sources: [source], elements: [element])

        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = UIColor(red: 0.26, green: 0.46, blue: 0.68, alpha: 1)
        material.transparency = 0.3
        material.blendMode = .add
        material.writesToDepthBuffer = false
        material.readsFromDepthBuffer = true
        geometry.materials = [material]

        let node = SCNNode(geometry: geometry)
        node.renderingOrder = -10
        return node
    }

    static func glow(size: Float) -> SCNNode {
        let plane = SCNPlane(width: CGFloat(size), height: CGFloat(size))
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = radialImage(color: cyan)
        material.blendMode = .add
        material.writesToDepthBuffer = false
        material.readsFromDepthBuffer = false
        material.isDoubleSided = true
        plane.materials = [material]

        let node = SCNNode(geometry: plane)
        node.eulerAngles = SCNVector3(-Float.pi / 2, 0, 0)
        node.renderingOrder = -20
        return node
    }

    // MARK: - Texture

    static func radialImage(color: UIColor) -> UIImage {
        let size = CGSize(width: 256, height: 256)
        let format = UIGraphicsImageRendererFormat.default()
        format.opaque = false
        let renderer = UIGraphicsImageRenderer(size: size, format: format)

        return renderer.image { context in
            let cg = context.cgContext
            let space = CGColorSpaceCreateDeviceRGB()
            let colors = [
                color.withAlphaComponent(0.5).cgColor,
                color.withAlphaComponent(0.0).cgColor
            ] as CFArray
            guard let gradient = CGGradient(colorsSpace: space, colors: colors, locations: [0, 1]) else { return }
            let center = CGPoint(x: size.width / 2, y: size.height / 2)
            cg.drawRadialGradient(
                gradient,
                startCenter: center,
                startRadius: 0,
                endCenter: center,
                endRadius: size.width / 2,
                options: []
            )
        }
    }
}
