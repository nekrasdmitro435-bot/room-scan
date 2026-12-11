//
//  StageViews.swift
//  Room Scan
//
//  The camera stage: live ARKit overlay, or the 3D preview stage when the
//  camera cannot run.
//

import ARKit
import Combine
import SwiftUI
import UIKit

// MARK: - Live camera

struct ARStageView: UIViewRepresentable {

    @ObservedObject var engine: ScanEngine

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        let scene = SCNScene()
        view.scene = scene
        view.session = engine.session
        view.automaticallyUpdatesLighting = true
        view.antialiasingMode = .multisampling2X
        view.backgroundColor = .black

        let container = SCNNode()
        container.name = "scanOverlay"
        scene.rootNode.addChildNode(container)

        let meshContainer = SCNNode()
        meshContainer.name = "meshOverlay"
        scene.rootNode.addChildNode(meshContainer)

        context.coordinator.attach(engine: engine, container: container, mesh: meshContainer)
        engine.claimSession()
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {
        engine.claimSession()
    }

    static func dismantleUIView(_ uiView: ARSCNView, coordinator: Coordinator) {
        coordinator.cancel()
    }

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    final class Coordinator {
        private var bag = Set<AnyCancellable>()
        private weak var container: SCNNode?
        private weak var meshContainer: SCNNode?

        func attach(engine: ScanEngine, container: SCNNode, mesh: SCNNode) {
            self.container = container
            self.meshContainer = mesh
            engine.$overlayPoints
                .sink { [weak self] points in
                    self?.render(points: points)
                }
                .store(in: &bag)
            engine.$liveMesh
                .sink { [weak self] sample in
                    self?.render(mesh: sample)
                }
                .store(in: &bag)
        }

        func cancel() {
            bag.removeAll()
            container?.geometry = nil
            meshContainer?.geometry = nil
        }

        private func render(points: [ScanPoint]) {
            guard let container else { return }
            guard !points.isEmpty else {
                container.geometry = nil
                return
            }
            container.geometry = VoxelCloud.geometry(points: points, voxelSize: 0.03, maxVoxels: 1800)
        }

        private func render(mesh sample: ScanEngine.MeshSample?) {
            guard let meshContainer, let sample else { return }
            guard let geometry = ScanModelContent.meshGeometry(positions: sample.positions, colors: sample.colors) else { return }
            let material = SCNMaterial()
            material.lightingModel = .constant
            material.diffuse.contents = UIColor.white
            material.isDoubleSided = true
            material.readsFromDepthBuffer = false
            material.writesToDepthBuffer = false
            material.fillMode = .lines
            material.emission.contents = UIColor(red: 0.35, green: 0.92, blue: 1.0, alpha: 1)
            material.transparency = 0.9
            geometry.materials = [material]
            meshContainer.geometry = geometry
        }
    }
}

// MARK: - Preview stage

struct PreviewStageView: UIViewRepresentable {

    let points: [ScanPoint]
    let generation: Int

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView(frame: .zero)
        view.backgroundColor = StageKit.ink
        view.scene = context.coordinator.scene
        view.antialiasingMode = .multisampling4X
        view.rendersContinuously = true
        view.allowsCameraControl = false
        context.coordinator.install()
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        context.coordinator.apply(points: points, generation: generation)
    }

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    final class Coordinator {

        let scene = SCNScene()

        private let rig = SCNNode()
        private let cameraNode = SCNNode()
        private let cloud = SCNNode()
        private let floor = SCNNode()
        private let glow = SCNNode()

        private var lastBuild: CFTimeInterval = 0
        private var lastCount = -1
        private var lastGeneration = -1

        init() {
            scene.background.contents = StageKit.ink

            cameraNode.camera = StageKit.camera(fieldOfView: 52)
            rig.addChildNode(cameraNode)
            scene.rootNode.addChildNode(rig)

            for light in StageKit.lights() {
                scene.rootNode.addChildNode(light)
            }

            floor.geometry = StageKit.grid(extent: 11, spacing: 0.5).geometry
            glow.geometry = StageKit.glow(size: 8).geometry
            glow.eulerAngles = SCNVector3(-Float.pi / 2, 0, 0)

            scene.rootNode.addChildNode(cloud)
            scene.rootNode.addChildNode(floor)
            scene.rootNode.addChildNode(glow)

            let spin = SCNAction.rotateBy(x: 0, y: 2 * .pi, z: 0, duration: 96)
            rig.runAction(.repeatForever(spin))

            updateCamera(distance: 6)
        }

        func install() {}

        func apply(points: [ScanPoint], generation: Int) {
            guard !points.isEmpty else { return }

            let now = CACurrentMediaTime()
            let countChanged = abs(points.count - lastCount) >= 30
            let generationChanged = generation != lastGeneration
            guard generationChanged || (countChanged && now - lastBuild > 0.3) else { return }

            lastBuild = now
            lastCount = points.count
            lastGeneration = generation

            let bounds = Bounds3(points: points)
            let center = bounds.center

            cloud.geometry = VoxelCloud.adaptiveGeometry(
                points: points,
                extent: bounds.extent,
                maxVoxels: 2800
            )
            cloud.position = SCNVector3(-center.x, -center.y, -center.z)

            let floorY = bounds.min.y - center.y
            floor.position = SCNVector3(0, floorY, 0)
            glow.position = SCNVector3(0, floorY + 0.002, 0)

            updateCamera(distance: StageKit.distance(for: bounds, fieldOfView: 52))
        }

        private func updateCamera(distance: Float) {
            let height = distance * 0.26
            cameraNode.position = SCNVector3(0, height, distance)
            cameraNode.eulerAngles = SCNVector3(atan2(-height, distance), 0, 0)
        }
    }
}
