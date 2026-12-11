//
//  ScanModelScene.swift
//  Room Scan
//
//  The orbitable 3D model of a finished scan: textured, wire, points, with
//  distance measuring and a first-person walk-through.
//

import SceneKit
import SwiftUI
import UIKit
import simd

// MARK: - Display mode

enum DisplayMode: String, CaseIterable, Identifiable {
    case points
    case mesh
    case textured
    case wire
    case coverage
    case splats

    var id: String { rawValue }

    var title: String {
        switch self {
        case .points: "Points"
        case .mesh: "Mesh"
        case .textured: "Photo"
        case .wire: "Wire"
        case .coverage: "Coverage"
        case .splats: "Splats"
        }
    }

    var symbol: String {
        switch self {
        case .points: "circle.grid.3x3.fill"
        case .mesh: "square.3.layers.3d"
        case .textured: "photo"
        case .wire: "grid"
        case .coverage: "waveform.path.ecg"
        case .splats: "sparkles"
        }
    }
}

// MARK: - Scene content

final class ScanModelContent {

    let scene = SCNScene()
    let bounds: Bounds3

    private let snapshot: ScanSnapshot
    private let contentNode = SCNNode()
    private let pointsNode = SCNNode()
    private let texturedNode = SCNNode()
    private let plainNode = SCNNode()
    private let fullMeshNode = SCNNode()
    private let wireNode = SCNNode()
    private let coverageNode = SCNNode()
    private let splatsNode = SCNNode()
    private let markersNode = SCNNode()
    private let pendingMarkersNode = SCNNode()
    private let committedMarkersNode = SCNNode()
    private var splatsBuilt = false

    /// Triangles (world coordinates, sampled) used for CPU ray tests: measuring.
    private var rayTriangles: [(a: SIMD3<Float>, b: SIMD3<Float>, c: SIMD3<Float>)] = []
    /// Points (world coordinates, sampled) used when there is no mesh.
    private var rayPoints: [SIMD3<Float>] = []

    init(snapshot: ScanSnapshot) {
        self.snapshot = snapshot
        self.bounds = Bounds3(min: snapshot.minBound, max: snapshot.maxBound)
        build()
    }

    func apply(mode: DisplayMode) {
        if mode == .splats && !splatsBuilt {
            splatsBuilt = true
            let splats = GaussianSplattingModule.buildSplats(from: snapshot)
            if let geom = GaussianSplattingModule.previewGeometry(splats: splats) {
                splatsNode.geometry = geom
            }
        }

        pointsNode.isHidden = mode != .points
        fullMeshNode.isHidden = mode != .mesh
        plainNode.isHidden = mode != .textured
        texturedNode.isHidden = mode != .textured
        wireNode.isHidden = mode != .wire
        coverageNode.isHidden = mode != .coverage
        splatsNode.isHidden = mode != .splats
    }

    /// World position of a tap in the view, ray-cast against the reconstruction.
    /// Converts the SceneKit rootNode ray into `contentNode` local space (+bounds.center)
    /// so hits match `rayTriangles` and `markersNode` coordinates accurately.
    func hitWorld(point: CGPoint, in view: SCNView) -> SCNVector3? {
        let near = view.unprojectPoint(SCNVector3(Float(point.x), Float(point.y), 0.02))
        let far = view.unprojectPoint(SCNVector3(Float(point.x), Float(point.y), 0.99))
        let center = bounds.center
        let origin = SIMD3<Float>(near.x, near.y, near.z) + center
        let target = SIMD3<Float>(far.x, far.y, far.z) + center
        var direction = target - origin
        let length = simd_length(direction)
        guard length > 0.0001 else { return nil }
        direction /= length

        if let hit = hitTriangles(origin: origin, direction: direction, limit: 25) {
            return SCNVector3(hit.x, hit.y, hit.z)
        }
        if let hit = hitPoints(origin: origin, direction: direction, radius: 0.055) {
            return SCNVector3(hit.x, hit.y, hit.z)
        }
        return nil
    }

    private func hitTriangles(origin: SIMD3<Float>, direction: SIMD3<Float>, limit: Float) -> SIMD3<Float>? {
        var closest: SIMD3<Float>?
        var closestDistance = limit

        for triangle in rayTriangles {
            let e1 = triangle.b - triangle.a
            let e2 = triangle.c - triangle.a
            let pvec = simd_cross(direction, e2)
            let det = simd_dot(e1, pvec)
            guard abs(det) > 1e-12 else { continue }
            let inverse = 1 / det
            let tvec = origin - triangle.a
            let u = simd_dot(tvec, pvec) * inverse
            guard u >= -0.001, u <= 1.001 else { continue }
            let qvec = simd_cross(tvec, e1)
            let v = simd_dot(direction, qvec) * inverse
            guard v >= -0.001, u + v <= 1.001 else { continue }
            let t = simd_dot(e2, qvec) * inverse
            guard t > 0.05, t < closestDistance else { continue }
            closestDistance = t
            closest = origin + direction * t
        }

        return closest
    }

    private func hitPoints(origin: SIMD3<Float>, direction: SIMD3<Float>, radius: Float) -> SIMD3<Float>? {
        var closest: SIMD3<Float>?
        var closestDistance: Float = limitDistance
        for point in rayPoints {
            let toPoint = point - origin
            let projection = simd_dot(toPoint, direction)
            guard projection > 0.05, projection < closestDistance else { continue }
            let offset = toPoint - direction * projection
            guard simd_length(offset) < radius else { continue }
            closestDistance = projection
            closest = point
        }
        return closest
    }

    private let limitDistance: Float = 25

    // MARK: Measuring

    private func local(_ world: SCNVector3) -> SCNVector3 {
        SCNVector3(world.x, world.y, world.z)
    }

    func pendingMarker(at world: SCNVector3) {
        clearPending()
        let marker = Self.marker(color: StageKit.cyan)
        marker.position = local(world)
        pendingMarkersNode.addChildNode(marker)
    }

    func clearPending() {
        for node in pendingMarkersNode.childNodes { node.removeFromParentNode() }
    }

    /// Adds a finished measurement: markers, a line and the distance label.
    func commit(a: SCNVector3, b: SCNVector3) {
        clearPending()
        committedMarkersNode.addChildNode(buildMeasurementGroup(from: a, to: b))
    }

    func updatePending(from a: SCNVector3, to b: SCNVector3) {
        clearPending()
        pendingMarkersNode.addChildNode(buildMeasurementGroup(from: a, to: b))
    }

    func clearMeasurements() {
        clearPending()
        for node in committedMarkersNode.childNodes { node.removeFromParentNode() }
    }

    var hasMeasurements: Bool {
        !committedMarkersNode.childNodes.isEmpty || !pendingMarkersNode.childNodes.isEmpty
    }

    private func buildMeasurementGroup(from a: SCNVector3, to b: SCNVector3) -> SCNNode {
        let group = SCNNode()
        let localA = local(a)
        let localB = local(b)

        let markerA = Self.marker(color: StageKit.cyan)
        markerA.position = localA
        let markerB = Self.marker(color: StageKit.violet)
        markerB.position = localB
        group.addChildNode(markerA)
        group.addChildNode(markerB)
        group.addChildNode(Self.link(from: localA, to: localB))
        let dist = sqrt(pow(localB.x - localA.x, 2) + pow(localB.y - localA.y, 2) + pow(localB.z - localA.z, 2))
        group.addChildNode(Self.label(
            text: String(format: "~%.2f m", dist),
            above: localB
        ))
        return group
    }

    // MARK: Build

    private func build() {
        scene.background.contents = StageKit.ink

        let center = bounds.center
        contentNode.position = SCNVector3(-center.x, -center.y, -center.z)
        scene.rootNode.addChildNode(contentNode)
        markersNode.addChildNode(pendingMarkersNode)
        markersNode.addChildNode(committedMarkersNode)
        contentNode.addChildNode(markersNode)

        let extent = bounds.extent
        let largest = Swift.max(extent.x, Swift.max(extent.y, extent.z))
        let stageSize = Swift.max(largest * 3.0, 4)
        let floorY = bounds.min.y - center.y

        let grid = StageKit.grid(extent: stageSize, spacing: 0.5)
        grid.position = SCNVector3(0, floorY, 0)
        scene.rootNode.addChildNode(grid)

        let glow = StageKit.glow(size: stageSize * 0.9)
        glow.position = SCNVector3(0, floorY + 0.002, 0)
        scene.rootNode.addChildNode(glow)

        for light in StageKit.lights() {
            scene.rootNode.addChildNode(light)
        }

        if let cloud = VoxelCloud.adaptiveGeometry(points: snapshot.points, extent: extent, maxVoxels: 6000) {
            pointsNode.geometry = cloud
            contentNode.addChildNode(pointsNode)
        }

        for patch in snapshot.texturePatches {
            guard let geometry = Self.texturedGeometry(positions: patch.positions, uvs: patch.uvs) else { continue }
            geometry.firstMaterial = Self.texturedMaterial(jpeg: patch.jpeg)
            texturedNode.addChildNode(SCNNode(geometry: geometry))
        }
        if let plain = Self.meshGeometry(positions: snapshot.plainPositions, colors: snapshot.plainColors) {
            plain.firstMaterial = Self.meshMaterial()
            plainNode.addChildNode(SCNNode(geometry: plain))
        }
        contentNode.addChildNode(texturedNode)
        contentNode.addChildNode(plainNode)

        if let mesh = Self.meshGeometry(positions: snapshot.meshPositions, colors: snapshot.meshColors) {
            mesh.firstMaterial = Self.meshMaterial()
            fullMeshNode.geometry = mesh
            contentNode.addChildNode(fullMeshNode)

            if let wire = mesh.copy() as? SCNGeometry {
                wire.materials = [Self.wireMaterial()]
                wireNode.geometry = wire
                wireNode.renderingOrder = 30
                contentNode.addChildNode(wireNode)
            }
        }

        if let cov = Self.coverageGeometry(positions: snapshot.meshPositions, confidences: snapshot.faceConfidences) {
            cov.firstMaterial = Self.meshMaterial()
            coverageNode.geometry = cov
            contentNode.addChildNode(coverageNode)
        }

        contentNode.addChildNode(splatsNode)

        let initialMode: DisplayMode
        if snapshot.hasTextures {
            initialMode = .textured
        } else if snapshot.hasMesh {
            initialMode = .mesh
        } else {
            initialMode = .points
        }
        apply(mode: initialMode)

        buildRayData()
    }

    /// Maps per-triangle confidence [0, 1] to a coverage heatmap (amber/rose = low, cyan/mint = high).
    static func coverageGeometry(positions: [Float], confidences: [Float]) -> SCNGeometry? {
        let triCount = positions.count / 9
        guard triCount > 0 else { return nil }
        var colors: [Float] = []
        colors.reserveCapacity(positions.count)

        for t in 0..<triCount {
            let c = t < confidences.count ? min(max(confidences[t], 0), 1) : 0.65
            let rgb: SIMD3<Float>
            if c < 0.45 {
                let k = c / 0.45
                rgb = Palette.mix(SIMD3<Float>(0.96, 0.35, 0.50), SIMD3<Float>(1.00, 0.72, 0.30), k)
            } else {
                let k = (c - 0.45) / 0.55
                rgb = Palette.mix(SIMD3<Float>(1.00, 0.72, 0.30), SIMD3<Float>(0.24, 0.90, 0.78), k)
            }
            for _ in 0..<3 {
                colors.append(rgb.x)
                colors.append(rgb.y)
                colors.append(rgb.z)
            }
        }
        return meshGeometry(positions: positions, colors: colors)
    }

    /// Samples the mesh (and points) for CPU ray tests, capped so taps stay fast.
    private func buildRayData() {
        var count = 0
        let stride: Int
        let triangleCount = snapshot.meshPositions.count / 9
        if triangleCount > 0 {
            stride = max(1, triangleCount / 180_000)
        } else {
            stride = 1
        }
        var index = 0
        while index + 8 < snapshot.meshPositions.count, count < 180_000 {
            rayTriangles.append((
                a: SIMD3<Float>(snapshot.meshPositions[index], snapshot.meshPositions[index + 1], snapshot.meshPositions[index + 2]),
                b: SIMD3<Float>(snapshot.meshPositions[index + 3], snapshot.meshPositions[index + 4], snapshot.meshPositions[index + 5]),
                c: SIMD3<Float>(snapshot.meshPositions[index + 6], snapshot.meshPositions[index + 7], snapshot.meshPositions[index + 8])
            ))
            count += 1
            index += 9 * stride
        }

        guard rayTriangles.isEmpty else { return }
        let points = snapshot.points
        let pointStride = max(1, points.count / 40_000)
        var pIndex = 0
        while pIndex < points.count {
            let point = points[pIndex]
            rayPoints.append(SIMD3<Float>(point.x, point.y, point.z))
            pIndex += pointStride
        }
    }

    // MARK: Geometry

    static func meshGeometry(positions: [Float], colors: [Float]) -> SCNGeometry? {
        guard positions.count >= 9, positions.count % 9 == 0, colors.count == positions.count else { return nil }

        let vertexCount = positions.count / 3
        var vertices: [SCNVector3] = []
        vertices.reserveCapacity(vertexCount)
        for index in 0..<vertexCount {
            vertices.append(SCNVector3(
                positions[index * 3],
                positions[index * 3 + 1],
                positions[index * 3 + 2]
            ))
        }

        var normals: [SCNVector3] = []
        normals.reserveCapacity(vertexCount)
        var triangle = 0
        while triangle + 8 < positions.count {
            let a = SIMD3<Float>(positions[triangle], positions[triangle + 1], positions[triangle + 2])
            let b = SIMD3<Float>(positions[triangle + 3], positions[triangle + 4], positions[triangle + 5])
            let c = SIMD3<Float>(positions[triangle + 6], positions[triangle + 7], positions[triangle + 8])

            var normal = simd_cross(b - a, c - a)
            let length = simd_length(normal)
            normal = length > 0.000_001 ? normal / length : SIMD3<Float>(0, 1, 0)
            let vector = SCNVector3(normal.x, normal.y, normal.z)
            normals.append(vector)
            normals.append(vector)
            normals.append(vector)
            triangle += 9
        }

        guard normals.count == vertexCount else { return nil }

        var indices: [Int32] = []
        indices.reserveCapacity(vertexCount)
        for index in 0..<vertexCount {
            indices.append(Int32(index))
        }

        let source = SCNGeometrySource(vertices: vertices)
        let normalSource = SCNGeometrySource(normals: normals)
        let colorData = colors.withUnsafeBytes { Data($0) }
        let colorSource = SCNGeometrySource(
            data: colorData,
            semantic: .color,
            vectorCount: vertexCount,
            usesFloatComponents: true,
            componentsPerVector: 3,
            bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0,
            dataStride: MemoryLayout<Float>.size * 3
        )
        let indexData = indices.withUnsafeBytes { Data($0) }
        let element = SCNGeometryElement(
            data: indexData,
            primitiveType: .triangles,
            primitiveCount: vertexCount / 3,
            bytesPerIndex: MemoryLayout<Int32>.size
        )

        return SCNGeometry(sources: [source, normalSource, colorSource], elements: [element])
    }

    static func meshMaterial() -> SCNMaterial {
        let material = SCNMaterial()
        material.lightingModel = .physicallyBased
        material.diffuse.contents = UIColor.white
        material.metalness.contents = 0.04
        material.roughness.contents = 0.9
        material.emission.contents = UIColor(red: 0.05, green: 0.09, blue: 0.15, alpha: 1)
        material.isDoubleSided = true
        return material
    }

    /// Triangles with their photo texture coordinates (six floats per triangle, top-left origin).
    static func texturedGeometry(positions: [Float], uvs: [Float]) -> SCNGeometry? {
        guard positions.count >= 9, positions.count % 9 == 0, uvs.count == positions.count / 9 * 6 else { return nil }

        let vertexCount = positions.count / 3
        var vertices: [SCNVector3] = []
        vertices.reserveCapacity(vertexCount)
        var texcoords: [CGPoint] = []
        texcoords.reserveCapacity(vertexCount)
        for index in 0..<vertexCount {
            vertices.append(SCNVector3(positions[index * 3], positions[index * 3 + 1], positions[index * 3 + 2]))
            texcoords.append(CGPoint(x: CGFloat(uvs[index * 2]), y: CGFloat(uvs[index * 2 + 1])))
        }

        let source = SCNGeometrySource(vertices: vertices)
        let uvSource = SCNGeometrySource(textureCoordinates: texcoords)
        let indices = (0..<vertexCount).map { Int32($0) }
        let indexData = indices.withUnsafeBytes { Data($0) }
        let element = SCNGeometryElement(
            data: indexData,
            primitiveType: .triangles,
            primitiveCount: vertexCount / 3,
            bytesPerIndex: MemoryLayout<Int32>.size
        )
        return SCNGeometry(sources: [source, uvSource], elements: [element])
    }

    /// Unlit, so the photo shows its real colours.
    static func texturedMaterial(jpeg: Data) -> SCNMaterial {
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = UIImage(data: jpeg)
        material.isDoubleSided = true
        return material
    }

    static func wireMaterial() -> SCNMaterial {
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.fillMode = .lines
        material.diffuse.contents = UIColor.black
        material.emission.contents = UIColor(red: 0.35, green: 0.92, blue: 1.0, alpha: 1)
        material.blendMode = .add
        material.isDoubleSided = true
        material.readsFromDepthBuffer = false
        material.writesToDepthBuffer = false
        material.transparency = 0.9
        return material
    }

    // MARK: Measuring pieces

    static func marker(color: UIColor) -> SCNNode {
        let sphere = SCNSphere(radius: 0.016)
        sphere.firstMaterial = Self.markerMaterial(color: color)
        let node = SCNNode(geometry: sphere)
        node.renderingOrder = 40
        return node
    }

    private static func markerMaterial(color: UIColor) -> SCNMaterial {
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = color
        material.emission.contents = color
        return material
    }

    static func link(from a: SCNVector3, to b: SCNVector3) -> SCNNode {
        let line = SCNGeometrySource(vertices: [a, b])
        var indices: [Int32] = [0, 1]
        let element = SCNGeometryElement(
            data: Data(bytes: &indices, count: 8),
            primitiveType: .line,
            primitiveCount: 1,
            bytesPerIndex: 4
        )
        let geometry = SCNGeometry(sources: [line], elements: [element])
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = UIColor.white
        material.emission.contents = UIColor(red: 0.35, green: 0.92, blue: 1.0, alpha: 1)
        geometry.materials = [material]
        let node = SCNNode(geometry: geometry)
        node.renderingOrder = 41
        return node
    }

    static func label(text: String, above position: SCNVector3) -> SCNNode {
        let plane = SCNPlane(width: 0.34, height: 0.09)
        plane.firstMaterial = Self.labelMaterial(text: text)
        let node = SCNNode(geometry: plane)
        node.position = SCNVector3(position.x, position.y + 0.075, position.z)
        node.constraints = [SCNBillboardConstraint()]
        node.renderingOrder = 42
        return node
    }

    private static func labelMaterial(text: String) -> SCNMaterial {
        let size = CGSize(width: 340, height: 90)
        let format = UIGraphicsImageRendererFormat.default()
        format.opaque = false
        let image = UIGraphicsImageRenderer(size: size, format: format).image { _ in
            let rect = CGRect(origin: .zero, size: size).insetBy(dx: 2, dy: 2)
            UIColor(red: 0.008, green: 0.012, blue: 0.030, alpha: 0.88).setFill()
            UIBezierPath(roundedRect: rect, cornerRadius: 18).fill()

            UIColor(red: 0.18, green: 0.85, blue: 0.96, alpha: 1).withAlphaComponent(0.9).setStroke()
            let border = UIBezierPath(roundedRect: rect, cornerRadius: 18)
            border.lineWidth = 3
            border.stroke()

            let attributes: [NSAttributedString.Key: Any] = [
                .font: UIFont.monospacedDigitSystemFont(ofSize: 40, weight: .bold),
                .foregroundColor: UIColor.white
            ]
            let attributed = NSAttributedString(string: text, attributes: attributes)
            let textSize = attributed.size()
            attributed.draw(
                at: CGPoint(x: (size.width - textSize.width) / 2, y: (size.height - textSize.height) / 2)
            )
        }

        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = image
        material.isDoubleSided = true
        material.readsFromDepthBuffer = false
        return material
    }
}

// MARK: - Orbit view

final class OrbitSCNView: SCNView {

    var autoRotates = true
    var isMeasuring = false { didSet { tapRecognizer?.isEnabled = isMeasuring } }
    var isWalking = false
    var walkVector: SIMD2<Float> = .zero
    var onMeasureTap: ((CGPoint, SCNView) -> Void)?
    var onMeasureDrag: ((CGPoint, SCNView) -> Void)?

    private let cameraNode = SCNNode()
    private var azimuth: Float = 0.8
    private var elevation: Float = 0.38
    private var radius: Float = 6
    private var defaultRadius: Float = 6
    private var startAzimuth: Float = 0
    private var startElevation: Float = 0
    private var startRadius: Float = 0
    private var idleSince: CFTimeInterval = 0
    private var displayLink: CADisplayLink?

    // Walk state
    private var walkYaw: Float = 0
    private var walkPitch: Float = 0
    private var walkPosition = SIMD3<Float>(repeating: 0)
    private var walkBounds = Bounds3(min: .zero, max: .one)
    private var lastStep: CFTimeInterval = 0
    private let walkSpeed: Float = 1.4
    private let eyeHeight: Float = 1.55

    override init(frame: CGRect, options: [String: Any]? = nil) {
        super.init(frame: frame, options: options)
        prepare()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        prepare()
    }

    private func prepare() {
        backgroundColor = StageKit.ink
        antialiasingMode = .multisampling4X
        rendersContinuously = true
        allowsCameraControl = false
        autoenablesDefaultLighting = false
        isPlaying = true

        let pan = UIPanGestureRecognizer(target: self, action: #selector(handlePan(_:)))
        pan.maximumNumberOfTouches = 1
        addGestureRecognizer(pan)

        let pinch = UIPinchGestureRecognizer(target: self, action: #selector(handlePinch(_:)))
        addGestureRecognizer(pinch)

        let doubleTap = UITapGestureRecognizer(target: self, action: #selector(handleDoubleTap))
        doubleTap.numberOfTapsRequired = 2
        addGestureRecognizer(doubleTap)

        let tap = UITapGestureRecognizer(target: self, action: #selector(handleTap(_:)))
        tap.numberOfTapsRequired = 1
        tap.isEnabled = isMeasuring
        addGestureRecognizer(tap)
        tapRecognizer = tap
    }

    private weak var tapRecognizer: UITapGestureRecognizer?

    // MARK: Setup

    func install(scene: SCNScene) {
        self.scene = scene
        if cameraNode.parent == nil {
            cameraNode.camera = StageKit.camera()
            scene.rootNode.addChildNode(cameraNode)
        }
        applyCamera()
    }

    func configure(bounds: Bounds3) {
        let distance = StageKit.distance(for: bounds)
        defaultRadius = distance
        radius = distance
        azimuth = 0.8
        elevation = 0.38
        applyCamera()
    }

    func stopAnimating() {
        displayLink?.invalidate()
        displayLink = nil
    }

    // MARK: Modes

    func enterWalk(bounds: Bounds3) {
        walkBounds = bounds
        let center = bounds.center
        walkPosition = SIMD3<Float>(center.x, bounds.min.y + eyeHeight, center.z)
        walkYaw = 0
        walkPitch = 0
        lastStep = CACurrentMediaTime()
        cameraNode.camera?.fieldOfView = 55
        applyWalkCamera()
    }

    private func applyCamera() {
        let horizontal = radius * cos(elevation)
        cameraNode.position = SCNVector3(
            horizontal * sin(azimuth),
            radius * sin(elevation),
            horizontal * cos(azimuth)
        )
        cameraNode.look(at: SCNVector3Zero, up: SCNVector3(0, 1, 0), localFront: SCNVector3(0, 0, -1))
    }

    private func applyWalkCamera() {
        cameraNode.position = SCNVector3(walkPosition.x, walkPosition.y, walkPosition.z)
        cameraNode.eulerAngles = SCNVector3(walkPitch, walkYaw, 0)
    }

    // MARK: Gestures

    @objc private func handlePan(_ gesture: UIPanGestureRecognizer) {
        let point = gesture.location(in: self)
        let translation = gesture.translation(in: self)
        switch gesture.state {
        case .began:
            startAzimuth = azimuth
            startElevation = elevation
            idleSince = CACurrentMediaTime()
            lastStep = CACurrentMediaTime()
        case .changed:
            if isMeasuring {
                onMeasureDrag?(point, self)
            } else if isWalking {
                walkYaw -= Float(translation.x) * 0.006
                walkPitch = Swift.min(Swift.max(walkPitch - Float(translation.y) * 0.004, -1.15), 1.15)
                applyWalkCamera()
                gesture.setTranslation(.zero, in: self)
            } else {
                azimuth = startAzimuth - Float(translation.x) * 0.008
                elevation = Swift.min(Swift.max(startElevation + Float(translation.y) * 0.006, -0.22), 1.30)
                applyCamera()
            }
        default:
            idleSince = CACurrentMediaTime()
        }
    }

    @objc private func handlePinch(_ gesture: UIPinchGestureRecognizer) {
        switch gesture.state {
        case .began:
            startRadius = radius
            idleSince = CACurrentMediaTime()
        case .changed:
            let scale = Swift.max(Float(gesture.scale), 0.05)
            if isWalking {
                let zoom = Swift.min(Swift.max(55 / CGFloat(scale), 38), 68)
                cameraNode.camera?.fieldOfView = zoom
            } else {
                radius = Swift.min(Swift.max(startRadius / scale, defaultRadius * 0.25), defaultRadius * 4)
                applyCamera()
            }
            idleSince = CACurrentMediaTime()
        default:
            idleSince = CACurrentMediaTime()
        }
    }

    @objc private func handleDoubleTap() {
        idleSince = CACurrentMediaTime()
        if isWalking {
            enterWalk(bounds: walkBounds)
            return
        }
        azimuth = 0.8
        elevation = 0.38
        radius = defaultRadius
        SCNTransaction.begin()
        SCNTransaction.animationDuration = 0.45
        applyCamera()
        SCNTransaction.commit()
    }

    @objc private func handleTap(_ gesture: UITapGestureRecognizer) {
        guard isMeasuring else { return }
        onMeasureTap?(gesture.location(in: self), self)
    }

    // MARK: Auto orbit

    override func didMoveToWindow() {
        super.didMoveToWindow()
        if window == nil {
            stopAnimating()
        } else if displayLink == nil {
            idleSince = CACurrentMediaTime()
            let link = CADisplayLink(target: self, selector: #selector(step(_:)))
            link.add(to: .main, forMode: .common)
            displayLink = link
        }
    }

    @objc private func step(_ link: CADisplayLink) {
        if isWalking {
            let now = CACurrentMediaTime()
            let delta = min(max(now - lastStep, 0), 0.1)
            lastStep = now
            moveWalk(delta: Float(delta))
            return
        }
        guard autoRotates, CACurrentMediaTime() - idleSince > 2.4 else { return }
        azimuth += 0.0030
        applyCamera()
    }

    private func moveWalk(delta: Float) {
        guard abs(walkVector.x) > 0.001 || abs(walkVector.y) > 0.001 else { return }

        let forward = SIMD3<Float>(
            -sin(walkYaw) * cos(walkPitch),
            sin(walkPitch),
            -cos(walkYaw) * cos(walkPitch)
        )
        let right = SIMD3<Float>(cos(walkYaw), 0, -sin(walkYaw))
        var step = forward * walkVector.y + right * walkVector.x
        let length = simd_length(step)
        guard length > 0.0001 else { return }
        step = step / length * min(length, 1) * walkSpeed * delta

        let low = boundsLowForWalk
        let high = boundsHighForWalk
        walkPosition.x = Swift.min(Swift.max(walkPosition.x + step.x, low.x), high.x)
        walkPosition.y = Swift.min(Swift.max(walkPosition.y + step.y, low.y), high.y)
        walkPosition.z = Swift.min(Swift.max(walkPosition.z + step.z, low.z), high.z)
        applyWalkCamera()
    }

    private var boundsLowForWalk: SIMD3<Float> {
        SIMD3<Float>(walkBounds.min.x + 0.25, walkBounds.min.y + eyeHeight, walkBounds.min.z + 0.25)
    }

    private var boundsHighForWalk: SIMD3<Float> {
        SIMD3<Float>(walkBounds.max.x - 0.25, walkBounds.min.y + eyeHeight + 0.6, walkBounds.max.z - 0.25)
    }
}

// MARK: - SwiftUI wrapper

struct OrbitSceneView: UIViewRepresentable {

    let snapshot: ScanSnapshot
    let mode: DisplayMode
    var autoRotates: Bool = true
    var isMeasuring: Bool = false
    var isWalking: Bool = false
    @Binding var walkVector: SIMD2<Float>
    var measureController: MeasureController?
    var onMeasureTap: ((CGPoint, SCNView) -> Void)?
    var onMeasureDrag: ((CGPoint, SCNView) -> Void)?

    func makeUIView(context: Context) -> OrbitSCNView {
        let content = ScanModelContent(snapshot: snapshot)
        context.coordinator.content = content
        measureController?.content = content

        let view = OrbitSCNView(frame: .zero, options: nil)
        view.install(scene: content.scene)
        view.configure(bounds: content.bounds)
        view.autoRotates = autoRotates
        content.apply(mode: mode)
        return view
    }

    func updateUIView(_ view: OrbitSCNView, context: Context) {
        let wasWalking = view.isWalking
        view.autoRotates = autoRotates && !isWalking && !isMeasuring
        view.isMeasuring = isMeasuring
        view.isWalking = isWalking
        view.walkVector = walkVector
        view.onMeasureTap = onMeasureTap
        view.onMeasureDrag = onMeasureDrag

        if isWalking && !wasWalking {
            view.enterWalk(bounds: context.coordinator.content?.bounds ?? SnapshotBounds(snapshot: snapshot).bounds)
        } else if !isWalking && wasWalking {
            view.configure(bounds: context.coordinator.content?.bounds ?? SnapshotBounds(snapshot: snapshot).bounds)
        }

        context.coordinator.content?.apply(mode: mode)
    }

    static func dismantleUIView(_ view: OrbitSCNView, coordinator: Coordinator) {
        view.stopAnimating()
    }

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    final class Coordinator {
        var content: ScanModelContent?
    }
}

/// Fallback bounds while the content view is being created.
private struct SnapshotBounds {
    let snapshot: ScanSnapshot
    var bounds: Bounds3 { snapshot.bounds }
}
// MARK: - Measuring controller

/// Tap two points on the reconstruction to measure between them. The first tap
/// drops the start marker, dragging moves the end marker live, and the second
/// tap commits the measurement with its distance label.
final class MeasureController: ObservableObject {

    weak var content: ScanModelContent?

    @Published private(set) var measurements: [MeasureRecord] = []
    @Published private(set) var hasPendingStart = false

    private var pendingStart: SCNVector3?

    struct MeasureRecord: Identifiable {
        let id = UUID()
        let a: SCNVector3
        let b: SCNVector3
        var metres: Float {
            let dx = a.x - b.x
            let dy = a.y - b.y
            let dz = a.z - b.z
            return sqrt(dx * dx + dy * dy + dz * dz)
        }
    }

    func tap(at point: CGPoint, in view: SCNView) {
        guard let content, let hit = content.hitWorld(point: point, in: view) else { return }
        if let start = pendingStart {
            content.commit(a: start, b: hit)
            measurements.insert(MeasureRecord(a: start, b: hit), at: 0)
            pendingStart = nil
            hasPendingStart = false
        } else {
            pendingStart = hit
            hasPendingStart = true
            content.pendingMarker(at: hit)
        }
        objectWillChange.send()
    }

    func drag(at point: CGPoint, in view: SCNView) {
        guard let content, let start = pendingStart, let hit = content.hitWorld(point: point, in: view) else { return }
        content.updatePending(from: start, to: hit)
        objectWillChange.send()
    }

    func clear() {
        pendingStart = nil
        hasPendingStart = false
        measurements.removeAll()
        content?.clearPending()
        content?.clearMeasurements()
        objectWillChange.send()
    }

    func finish() {
        pendingStart = nil
        hasPendingStart = false
        content?.clearPending()
        objectWillChange.send()
    }
}