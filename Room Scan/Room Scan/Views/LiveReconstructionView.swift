//
//  LiveReconstructionView.swift
//  Room Scan
//
//  Renders the live growing 3D reconstruction (points, incremental mesh,
//  wireframe, or coverage heatmap) both as a compact HUD inset and as an
//  expanded split-screen or full-screen 3D view while walking around.
//

import SceneKit
import SwiftUI
import UIKit

enum LiveDisplayStyle: String, CaseIterable, Identifiable {
    case mesh
    case points
    case wire
    case coverage

    var id: String { rawValue }

    var title: String {
        switch self {
        case .mesh: return "Mesh"
        case .points: return "Points"
        case .wire: return "Wire"
        case .coverage: return "Coverage"
        }
    }
}

struct LiveReconstructionView: View {

    @ObservedObject var engine: ScanEngine
    var style: LiveDisplayStyle = .mesh
    var isExpanded: Bool = false

    var body: some View {
        ZStack {
            LiveReconstructionSceneView(
                points: engine.overlayPoints,
                mesh: engine.liveMesh,
                underObserved: engine.underObservedCells,
                style: style
            )
            .ignoresSafeArea()
            .clipShape(RoundedRectangle(cornerRadius: isExpanded ? 0 : 16, style: .continuous))

            VStack {
                HStack {
                    Text(isExpanded ? "LIVE 3D · \(style.title.uppercased())" : "LIVE 3D")
                        .font(.system(size: isExpanded ? 9.5 : 8, weight: .bold, design: .rounded))
                        .tracking(1.2)
                        .foregroundStyle(Theme.cyan)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(.ultraThinMaterial, in: Capsule())
                    Spacer(minLength: 0)
                }
                Spacer(minLength: 0)
            }
            .padding(isExpanded ? 14 : 7)
        }
        .frame(
            maxWidth: isExpanded ? .infinity : 148,
            maxHeight: isExpanded ? .infinity : 108
        )
        .overlay {
            if !isExpanded {
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .strokeBorder(Color.white.opacity(0.14), lineWidth: 0.5)
            }
        }
    }
}

private struct LiveReconstructionSceneView: UIViewRepresentable {

    let points: [ScanPoint]
    let mesh: ScanEngine.MeshSample?
    let underObserved: [SIMD3<Float>]
    let style: LiveDisplayStyle

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView(frame: .zero)
        view.backgroundColor = StageKit.ink
        view.scene = context.coordinator.scene
        view.antialiasingMode = .multisampling2X
        view.rendersContinuously = true
        view.allowsCameraControl = false
        view.autoenablesDefaultLighting = false
        view.isPlaying = true
        context.coordinator.install()
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        context.coordinator.apply(
            points: points,
            mesh: mesh,
            underObserved: underObserved,
            style: style
        )
    }

    static func dismantleUIView(_ view: SCNView, coordinator: Coordinator) {
        coordinator.stop()
    }

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    final class Coordinator {
        let scene = SCNScene()

        private let rig = SCNNode()
        private let cameraNode = SCNNode()
        private let content = SCNNode()
        private let cloudNode = SCNNode()
        private let meshNode = SCNNode()
        private let wireNode = SCNNode()
        private let coverageNode = SCNNode()
        private let indicatorsNode = SCNNode()

        private var lastPointCount = -1
        private var lastMeshVersion = -1
        private var currentBounds = Bounds3(min: .zero, max: .one)

        init() {
            scene.background.contents = StageKit.ink
            cameraNode.camera = StageKit.camera(fieldOfView: 52)
            rig.addChildNode(cameraNode)
            scene.rootNode.addChildNode(rig)
            for light in StageKit.lights() {
                scene.rootNode.addChildNode(light)
            }
            content.addChildNode(cloudNode)
            content.addChildNode(meshNode)
            content.addChildNode(wireNode)
            content.addChildNode(coverageNode)
            content.addChildNode(indicatorsNode)
            scene.rootNode.addChildNode(content)

            let spin = SCNAction.rotateBy(x: 0, y: 2 * .pi, z: 0, duration: 54)
            rig.runAction(.repeatForever(spin))
        }

        func install() {
            cameraNode.position = SCNVector3(0, 1.5, 3.6)
            cameraNode.look(at: SCNVector3Zero, up: SCNVector3(0, 1, 0), localFront: SCNVector3(0, 0, -1))
        }

        func stop() {
            rig.removeAllActions()
        }

        func apply(
            points: [ScanPoint],
            mesh: ScanEngine.MeshSample?,
            underObserved: [SIMD3<Float>],
            style: LiveDisplayStyle
        ) {
            // Update points geometry when count changes noticeably
            if !points.isEmpty && abs(points.count - lastPointCount) >= 24 {
                lastPointCount = points.count
                let bounds = Bounds3(points: points)
                currentBounds = bounds
                cloudNode.geometry = VoxelCloud.adaptiveGeometry(
                    points: points,
                    extent: bounds.extent,
                    maxVoxels: 1600
                )
                recenterCamera(bounds: bounds)
            }

            // Update incremental mesh geometry when a new chunk version arrives
            if let mesh, mesh.version != lastMeshVersion {
                lastMeshVersion = mesh.version
                if let geom = ScanModelContent.meshGeometry(positions: mesh.positions, colors: mesh.colors) {
                    geom.firstMaterial = ScanModelContent.meshMaterial()
                    meshNode.geometry = geom

                    if let wire = geom.copy() as? SCNGeometry {
                        wire.materials = [ScanModelContent.wireMaterial()]
                        wireNode.geometry = wire
                    }
                }
                if let cov = ScanModelContent.coverageGeometry(positions: mesh.positions, confidences: mesh.confidences) {
                    cov.firstMaterial = ScanModelContent.meshMaterial()
                    coverageNode.geometry = cov
                }
            }

            // Update amber pulse beacons for under-observed areas needing more viewpoints
            updateIndicators(underObserved, visible: style == .coverage || style == .mesh)

            let hasMesh = meshNode.geometry != nil
            cloudNode.isHidden = !(style == .points || !hasMesh)
            meshNode.isHidden = !(style == .mesh && hasMesh)
            wireNode.isHidden = !(style == .wire && hasMesh)
            coverageNode.isHidden = !(style == .coverage && hasMesh)
        }

        private func recenterCamera(bounds: Bounds3) {
            let center = bounds.center
            content.position = SCNVector3(-center.x, -center.y, -center.z)
            let distance = StageKit.distance(for: bounds, fieldOfView: 52)
            rig.position = SCNVector3Zero
            cameraNode.position = SCNVector3(0, distance * 0.34, distance)
            cameraNode.look(at: SCNVector3Zero, up: SCNVector3(0, 1, 0), localFront: SCNVector3(0, 0, -1))
        }

        private func updateIndicators(_ cells: [SIMD3<Float>], visible: Bool) {
            indicatorsNode.isHidden = !visible
            guard visible else { return }
            for child in indicatorsNode.childNodes { child.removeFromParentNode() }
            guard !cells.isEmpty else { return }

            let dot = SCNSphere(radius: 0.045)
            let mat = SCNMaterial()
            mat.lightingModel = .constant
            mat.diffuse.contents = UIColor(red: 1.0, green: 0.72, blue: 0.32, alpha: 0.75)
            mat.emission.contents = UIColor(red: 1.0, green: 0.72, blue: 0.32, alpha: 0.75)
            dot.firstMaterial = mat

            for pos in cells.prefix(12) {
                let node = SCNNode(geometry: dot)
                node.position = SCNVector3(pos.x, pos.y, pos.z)
                indicatorsNode.addChildNode(node)
            }
        }
    }
}
