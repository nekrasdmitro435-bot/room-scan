//
//  FloorPlanView.swift
//  Room Scan
//
//  Top-down floor plan built from the reconstruction: the room's walls in
//  plan view, with detected door and window openings marked, and the overall
//  width and depth labelled. Measurements are estimates from the scan.
//

import SwiftUI
import UIKit
import simd

// MARK: - Plan model

private struct PlanCell {
    let column: Int32
    let row: Int32
    let category: ScanCategory
}

private struct FloorPlan {
    var wallCells: [PlanCell] = []
    var openingCells: [PlanCell] = []
    var furnitureCells: [PlanCell] = []
    var minX: Float = 0
    var minZ: Float = 0
    var width: Float = 1
    var depth: Float = 1
    var cellSize: Float = 0.05
    var classified = false
    var uncertaintyMetres: Float = 0.08

    var pixelWidth: CGFloat { CGFloat(width) }
    var pixelDepth: CGFloat { CGFloat(depth) }
}

private struct PlanBuilder {
    static func build(from snapshot: ScanSnapshot) -> FloorPlan {
        let floor = snapshot.minBound.y
        let band: ClosedRange<Float> = (floor + 0.12)...(floor + 2.35)
        var plan = FloorPlan()
        let analysis = EnvironmentAnalyzer.analyze(snapshot)
        plan.uncertaintyMetres = analysis.uncertaintyMetres

        let triangles = snapshot.meshPositions.count / 9
        let hasCategories = snapshot.faceCategories.count == triangles && triangles > 0
        plan.classified = hasCategories

        var low = SIMD2<Float>(repeating: .greatestFiniteMagnitude)
        var high = SIMD2<Float>(repeating: -.greatestFiniteMagnitude)
        let cell: Float = 0.05

        func record(_ centroid: SIMD2<Float>, _ category: ScanCategory) {
            low = simd_min(low, centroid)
            high = simd_max(high, centroid)
            let cellPlan = PlanCell(
                column: Int32((centroid.x / cell).rounded(.down)),
                row: Int32((centroid.y / cell).rounded(.down)),
                category: category
            )
            if category == .door || category == .window {
                plan.openingCells.append(cellPlan)
            } else if category == .table || category == .seat {
                plan.furnitureCells.append(cellPlan)
            } else {
                plan.wallCells.append(cellPlan)
            }
        }

        if hasCategories {
            for triangle in 0..<triangles {
                let base = triangle * 9
                var ySum: Float = 0
                var xSum: Float = 0
                var zSum: Float = 0
                for corner in 0..<3 {
                    let offset = base + corner * 3
                    xSum += snapshot.meshPositions[offset]
                    ySum += snapshot.meshPositions[offset + 1]
                    zSum += snapshot.meshPositions[offset + 2]
                }
                let y = ySum / 3
                guard band.contains(y) else { continue }

                guard let category = ScanCategory.fromMeshCode(snapshot.faceCategories[triangle]) else { continue }
                if category == .wall || category == .door || category == .window || category == .table || category == .seat {
                    record(SIMD2<Float>(xSum / 3, zSum / 3), category)
                }
            }
        }

        // Fallback to point cloud slice if no classified wall triangles exist
        if plan.wallCells.isEmpty && plan.openingCells.isEmpty {
            plan.classified = false
            for point in snapshot.points {
                guard band.contains(point.y) else { continue }
                record(SIMD2<Float>(point.x, point.z), .object)
            }
        }

        if low.x > high.x {
            low = .zero
            high = .zero
        }
        plan.minX = low.x
        plan.minZ = low.y
        plan.width = max(high.x - low.x, 0.2)
        plan.depth = max(high.y - low.y, 0.2)
        plan.cellSize = cell
        return plan
    }
}

// MARK: - Canvas

private struct PlanCanvas: View {
    let plan: FloorPlan
    var size: CGFloat = 1000

    var body: some View {
        Canvas { context, canvas in
            let scale = min(canvas.width / CGFloat(plan.width), canvas.height / CGFloat(plan.depth)) * 0.90
            let offsetX = (canvas.width - CGFloat(plan.width) * scale) / 2
            let offsetY = (canvas.height - CGFloat(plan.depth) * scale) / 2

            func point(_ cell: PlanCell) -> CGRect {
                let wx = CGFloat(cell.column) * CGFloat(plan.cellSize) - CGFloat(plan.minX)
                let wz = CGFloat(cell.row) * CGFloat(plan.cellSize) - CGFloat(plan.minZ)
                return CGRect(
                    x: offsetX + wx * scale,
                    y: offsetY + wz * scale,
                    width: max(CGFloat(plan.cellSize) * scale + 1, 1.8),
                    height: max(CGFloat(plan.cellSize) * scale + 1, 1.8)
                )
            }

            // Reference 1-metre grid
            var grid = Path()
            let startX = floor(plan.minX)
            var gx = startX
            while gx <= plan.minX + plan.width + 0.01 {
                if gx >= plan.minX {
                    let x = offsetX + CGFloat(gx - plan.minX) * scale
                    grid.move(to: CGPoint(x: x, y: offsetY))
                    grid.addLine(to: CGPoint(x: x, y: offsetY + CGFloat(plan.depth) * scale))
                }
                gx += 1.0
            }
            let startZ = floor(plan.minZ)
            var gz = startZ
            while gz <= plan.minZ + plan.depth + 0.01 {
                if gz >= plan.minZ {
                    let y = offsetY + CGFloat(gz - plan.minZ) * scale
                    grid.move(to: CGPoint(x: offsetX, y: y))
                    grid.addLine(to: CGPoint(x: offsetX + CGFloat(plan.width) * scale, y: y))
                }
                gz += 1.0
            }
            context.stroke(grid, with: .color(Color.white.opacity(0.08)), lineWidth: 1)

            // Furniture footprints
            for cell in plan.furnitureCells {
                let color: Color = cell.category == .table ? Theme.amber.opacity(0.45) : Theme.violet.opacity(0.45)
                context.fill(Path(point(cell)), with: .color(color))
            }

            // Walls
            for cell in plan.wallCells {
                context.fill(Path(point(cell)), with: .color(Theme.cyan.opacity(0.88)))
            }

            // Doors & windows
            for cell in plan.openingCells {
                let color: Color = cell.category == .door ? Theme.mint : Theme.sky
                let rect = point(cell).insetBy(dx: -0.5, dy: -0.5)
                context.fill(Path(rect), with: .color(color))
            }
        }
    }
}

// MARK: - View

struct FloorPlanView: View {

    let snapshot: ScanSnapshot
    var title: String?

    @Environment(\.dismiss) private var dismiss
    @State private var sharePayload: SharePayload?

    private var plan: FloorPlan { PlanBuilder.build(from: snapshot) }

    var body: some View {
        ZStack {
            Theme.inkDeep.ignoresSafeArea()
            planBody
            header
        }
        .preferredColorScheme(.dark)
        .sheet(item: $sharePayload) { payload in
            ActivityView(items: payload.items)
        }
    }

    private var planBody: some View {
        VStack(spacing: 16) {
            PlanCanvas(plan: plan)
                .frame(maxWidth: .infinity)
                .aspectRatio(CGFloat(plan.width) / CGFloat(plan.depth), contentMode: .fit)
                .padding(18)
                .glassPanel(cornerRadius: 24)
                .padding(.horizontal, 18)

            labels
        }
    }

    private var labels: some View {
        VStack(spacing: 12) {
            HStack(spacing: 18) {
                dimension(String(format: "%.1f m", plan.width), "width")
                dimension(String(format: "%.1f m", plan.depth), "depth")
                dimension(String(format: "±%.2f m", plan.uncertaintyMetres), "est. error")
            }

            if plan.classified {
                HStack(spacing: 12) {
                    legend(Theme.cyan, "Walls")
                    legend(Theme.amber, "Tables")
                    legend(Theme.violet, "Seats")
                    legend(Theme.mint, "Doors")
                    legend(Theme.sky, "Windows")
                }
            } else {
                Text("Plan generated from geometric point cloud footprint.")
                    .font(.system(size: 10, weight: .regular, design: .rounded))
                    .foregroundStyle(Theme.faint)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 24)
            }

            Text("Approximate camera-derived estimates (±\(String(format: "%.2f", plan.uncertaintyMetres)) m), not survey measurements.")
                .font(.system(size: 9, weight: .regular, design: .rounded))
                .foregroundStyle(Theme.faint)
        }
    }

    private func dimension(_ value: String, _ label: String) -> some View {
        VStack(spacing: 2) {
            Text(value)
                .font(.system(size: 17, weight: .semibold, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(Theme.body)
            Text(label.uppercased())
                .font(.system(size: 8, weight: .semibold, design: .rounded))
                .tracking(1.2)
                .foregroundStyle(Theme.faint)
        }
    }

    private func legend(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 5) {
            Circle()
                .fill(color)
                .frame(width: 6, height: 6)
            Text(text)
                .font(.system(size: 10, weight: .medium, design: .rounded))
                .foregroundStyle(Theme.dim)
        }
    }

    private var header: some View {
        VStack {
            HStack {
                roundButton(icon: "xmark") {
                    dismiss()
                }
                Spacer(minLength: 0)
                VStack(spacing: 3) {
                    Theme.caption("Floor plan")
                    Text(title ?? "Room Scan")
                        .font(.system(size: 15, weight: .semibold, design: .rounded))
                        .foregroundStyle(Theme.body)
                }
                Spacer(minLength: 0)
                roundButton(icon: "square.and.arrow.up") {
                    exportImage()
                }
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 18)
        .padding(.top, 8)
    }

    private func roundButton(icon: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(Theme.body)
                .frame(width: 42, height: 42)
                .background(.ultraThinMaterial, in: Circle())
                .overlay(Circle().strokeBorder(Color.white.opacity(0.1), lineWidth: 0.5))
        }
        .buttonStyle(.plain)
    }

    private func exportImage() {
        let renderer = ImageRenderer(content:
            ZStack {
                Theme.ink.ignoresSafeArea()
                PlanCanvas(plan: plan)
                    .aspectRatio(CGFloat(plan.width) / CGFloat(plan.depth), contentMode: .fit)
                    .padding(64)
            }
            .frame(width: 1200, height: 1200)
        )
        renderer.scale = 1

        let stamp = ISO8601DateFormatter().string(from: .now).replacingOccurrences(of: ":", with: "-")
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("RoomScan-plan-\(stamp).png")

        if let uiImage = renderer.uiImage, let data = uiImage.pngData() {
            do {
                try data.write(to: url, options: .atomic)
                sharePayload = SharePayload(items: [url])
            } catch {
                // Failed to write PNG; do not present an empty share sheet.
            }
        }
    }
}