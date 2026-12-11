//
//  Scene3DView.swift
//  Room Scan
//
//  A finished scan, floating in 3D and free to orbit, measure, walk through,
//  or open as a top-down floor plan.
//

import SwiftUI
import UIKit

struct Scene3DView: View {

    let snapshot: ScanSnapshot
    var title: String?
    var shareTitle: String = "RoomScan"

    @Environment(\.dismiss) private var dismiss

    @State private var mode: DisplayMode = .points
    @State private var autoRotate = true
    @State private var sharePayload: SharePayload?
    @State private var shareFailed = false
    @State private var isMeasuring = false
    @State private var isWalking = false
    @State private var walkVector = SIMD2<Float>(repeating: 0)
    @State private var showFloorPlan = false
    @State private var analysis: RoomAnalysis?
    @StateObject private var measure = MeasureController()

    @Namespace private var segment

    var body: some View {
        ZStack {
            Theme.inkDeep.ignoresSafeArea()

            OrbitSceneView(
                snapshot: snapshot,
                mode: mode,
                autoRotates: autoRotate && !isWalking && !isMeasuring,
                isMeasuring: isMeasuring,
                isWalking: isWalking,
                walkVector: $walkVector,
                measureController: measure,
                onMeasureTap: { point, view in
                    measure.tap(at: point, in: view)
                },
                onMeasureDrag: { point, view in
                    measure.drag(at: point, in: view)
                }
            )
            .ignoresSafeArea()

            vignette

            VStack(spacing: 0) {
                header
                Spacer(minLength: 0)
                if isMeasuring {
                    measureBanner
                }
                footer
            }
            .padding(.horizontal, 18)
            .padding(.top, 8)
            .padding(.bottom, 14)
        }
        .background(Theme.ink)
        .preferredColorScheme(.dark)
        .animation(.spring(response: 0.3, dampingFraction: 0.82), value: mode)
        .animation(.easeInOut(duration: 0.25), value: isMeasuring)
        .animation(.easeInOut(duration: 0.25), value: isWalking)
        .sheet(item: $sharePayload) { payload in
            ActivityView(items: payload.items)
        }
        .alert("Couldn't export this scan", isPresented: $shareFailed) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(exportErrorMessage)
        }
        .fullScreenCover(isPresented: $showFloorPlan) {
            FloorPlanView(snapshot: snapshot, title: title)
        }
        .onAppear {
            if analysis == nil {
                analysis = EnvironmentAnalyzer.analyze(snapshot)
            }
            if snapshot.hasTextures {
                mode = .textured
            } else if snapshot.hasMesh {
                mode = .mesh
            } else {
                mode = .points
            }
        }
        .onDisappear {
            walkVector = .zero
        }
    }

    private var exportErrorMessage: String {
        if !snapshot.hasMesh && !snapshot.hasPoints {
            return "This scan has no geometry to export."
        }
        return "Try a shorter scan, or share the point cloud instead."
    }

    // MARK: - Chrome

    private var vignette: some View {
        LinearGradient(
            stops: [
                Gradient.Stop(color: .black.opacity(0.55), location: 0),
                Gradient.Stop(color: .black.opacity(0.0), location: 0.35),
                Gradient.Stop(color: .black.opacity(0.0), location: 0.62),
                Gradient.Stop(color: .black.opacity(0.75), location: 1)
            ],
            startPoint: .top,
            endPoint: .bottom
        )
        .ignoresSafeArea()
        .allowsHitTesting(false)
    }

    private var header: some View {
        HStack(alignment: .top, spacing: 12) {
            roundButton(icon: "xmark") {
                dismiss()
            }

            Spacer(minLength: 0)

            VStack(spacing: 3) {
                Theme.caption(title ?? "Reconstruction")
                Text(snapshot.mode.title)
                    .font(.system(size: 15, weight: .semibold, design: .rounded))
                    .foregroundStyle(Theme.body)
                Text(snapshot.capturedLabel)
                    .font(.system(size: 10, weight: .regular, design: .rounded))
                    .foregroundStyle(Theme.faint)
            }

            Spacer(minLength: 0)

            roundButton(icon: "square.and.arrow.up") {
                share()
            }
        }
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

    private var measureBanner: some View {
        HStack(spacing: 8) {
            Image(systemName: "ruler")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(Theme.cyan)
            Text(measure.hasPendingStart ? "Drag to the second point, then lift" : "Tap the first point")
                .font(.system(size: 12, weight: .medium, design: .rounded))
                .foregroundStyle(Theme.dim)
            if !measure.measurements.isEmpty || measure.hasPendingStart {
                Spacer(minLength: 8)
                Button("Clear") {
                    measure.clear()
                }
                .font(.system(size: 12, weight: .semibold, design: .rounded))
                .foregroundStyle(Theme.amber)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .glassPanel(cornerRadius: 20)
        .transition(.move(edge: .top).combined(with: .opacity))
    }

    private var footer: some View {
        VStack(spacing: 10) {
            if isWalking {
                WalkJoystick(vector: $walkVector)
                    .padding(.horizontal, 6)
                    .padding(.bottom, 4)
            }

            if isMeasuring && !measure.measurements.isEmpty {
                measuresStrip
            }

            if !snapshot.categories.isEmpty {
                categories
            }

            HStack(spacing: 8) {
                chip(Theme.compact(snapshot.pointCount), "points")
                if snapshot.hasMesh {
                    chip(Theme.compact(snapshot.triangleCount), "triangles")
                }
                chip(analysis?.dimensionsLabel ?? snapshot.sizeLabel, "est. size")
            }

            if snapshot.hasMesh || snapshot.hasPoints {
                segmented
            }

            HStack(spacing: 8) {
                toolButton("ruler", "Measure", active: isMeasuring) {
                    withAnimation {
                        if isWalking { isWalking = false; walkVector = .zero }
                        isMeasuring.toggle()
                        if isMeasuring { autoRotate = false } else { measure.finish() }
                    }
                }
                toolButton("figure.walk", "Walk", active: isWalking) {
                    withAnimation {
                        if isMeasuring { isMeasuring = false; measure.finish() }
                        isWalking.toggle()
                        if !isWalking { walkVector = .zero }
                        autoRotate = isWalking ? false : autoRotate
                    }
                }
                toolButton("map", "Plan", active: false) {
                    showFloorPlan = true
                }
            }

            Button {
                autoRotate.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: autoRotate ? "pause.fill" : "play.fill")
                        .font(.system(size: 9, weight: .bold))
                    Text(autoRotate ? "Pause turntable" : "Spin the model")
                        .font(.system(size: 11, weight: .semibold, design: .rounded))
                }
                .foregroundStyle(Theme.dim)
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(.ultraThinMaterial, in: Capsule())
                .overlay(Capsule().strokeBorder(Color.white.opacity(0.08), lineWidth: 0.5))
            }
            .buttonStyle(.plain)
        }
    }

    private var measuresStrip: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(measure.measurements) { record in
                    Text(String(format: "%.2f m", record.metres))
                        .font(.system(size: 11, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(Theme.body)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(.ultraThinMaterial, in: Capsule())
                        .overlay(Capsule().strokeBorder(Theme.cyan.opacity(0.35), lineWidth: 0.5))
                }
                Text("estimates")
                    .font(.system(size: 9, weight: .medium, design: .rounded))
                    .foregroundStyle(Theme.faint)
                    .padding(.leading, 2)
            }
            .padding(.horizontal, 2)
        }
        .frame(height: 24)
    }

    private var categories: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(snapshot.categories, id: \.self) { category in
                    HStack(spacing: 5) {
                        Circle()
                            .fill(category.color)
                            .frame(width: 5, height: 5)
                        Text(category.title)
                            .font(.system(size: 10, weight: .medium, design: .rounded))
                            .foregroundStyle(Theme.dim)
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 6)
                    .background(.ultraThinMaterial, in: Capsule())
                    .overlay(Capsule().strokeBorder(Color.white.opacity(0.08), lineWidth: 0.5))
                }
            }
            .padding(.horizontal, 2)
        }
        .frame(height: 27)
    }

    private func toolButton(_ icon: String, _ label: String, active: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.system(size: 11, weight: .semibold))
                Text(label)
                    .font(.system(size: 11, weight: .semibold, design: .rounded))
            }
            .foregroundStyle(active ? Color.black.opacity(0.82) : Theme.dim)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 8)
            .background {
                if active {
                    Capsule().fill(Theme.accentGradient)
                } else {
                    Capsule().fill(Color.white.opacity(0.07))
                }
            }
            .overlay(Capsule().strokeBorder(Color.white.opacity(0.1), lineWidth: 0.5))
        }
        .buttonStyle(.plain)
    }

    private func chip(_ value: String, _ label: String) -> some View {
        VStack(spacing: 2) {
            Text(value)
                .font(.system(size: 13, weight: .semibold, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(Theme.body)
            Text(label.uppercased())
                .font(.system(size: 7.5, weight: .semibold, design: .rounded))
                .tracking(1.1)
                .foregroundStyle(Theme.faint)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 8)
        .glassPanel(cornerRadius: 16)
    }

    private var segmented: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 4) {
                ForEach(availableModes) { option in
                    Button {
                        mode = option
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: option.symbol)
                                .font(.system(size: 10.5, weight: .semibold))
                            Text(option.title)
                                .font(.system(size: 11.5, weight: .semibold, design: .rounded))
                        }
                        .foregroundStyle(mode == option ? Color.black.opacity(0.82) : Theme.dim)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8.5)
                        .background {
                            if mode == option {
                                Capsule()
                                    .fill(Theme.accentGradient)
                                    .matchedGeometryEffect(id: "segment", in: segment)
                            }
                        }
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(4)
        }
        .glassPanel(cornerRadius: 22)
    }

    private var availableModes: [DisplayMode] {
        if snapshot.hasMesh {
            return DisplayMode.allCases
        }
        return [.points, .splats]
    }

    // MARK: - Actions

    private func share() {
        do {
            let items = try ScanExporter.write(snapshot)
            guard !items.isEmpty else { shareFailed = true; return }
            sharePayload = SharePayload(items: items)
        } catch {
            shareFailed = true
        }
    }
}

// MARK: - Walk joystick

/// A thumbstick that drives the walk-through camera; springs back to centre.
struct WalkJoystick: View {

    @Binding var vector: SIMD2<Float>

    @State private var knob: CGSize = .zero
    private let radius: CGFloat = 52

    var body: some View {
        HStack {
            Spacer()
            joystick
            Spacer()
                .frame(width: 96)
        }
    }

    private var joystick: some View {
        ZStack {
            Circle()
                .fill(.ultraThinMaterial)
                .overlay(Circle().strokeBorder(Color.white.opacity(0.12), lineWidth: 0.5))
                .frame(width: radius * 2, height: radius * 2)

            Circle()
                .fill(Theme.accentGradient)
                .frame(width: 46, height: 46)
                .shadow(color: Theme.cyan.opacity(0.35), radius: 10)
                .offset(knob)

            Image(systemName: "arrow.up")
                .font(.system(size: 9, weight: .bold))
                .foregroundStyle(Color.black.opacity(0.7))
                .offset(x: 0, y: -radius - 12)
        }
        .contentShape(Circle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { value in
                    let start = value.startLocation
                    let raw = CGSize(
                        width: value.location.x - start.x,
                        height: value.location.y - start.y
                    )
                    let distance = sqrt(raw.width * raw.width + raw.height * raw.height)
                    let clamped = min(distance, radius)
                    let scale = distance > 0 ? clamped / distance : 0
                    knob = CGSize(width: raw.width * scale, height: raw.height * scale)

                    vector = SIMD2<Float>(
                        Float(knob.width / radius),
                        Float(-knob.height / radius)
                    )
                }
                .onEnded { _ in
                    withAnimation(.spring(response: 0.25, dampingFraction: 0.7)) {
                        knob = .zero
                    }
                    vector = .zero
                }
        )
    }
}