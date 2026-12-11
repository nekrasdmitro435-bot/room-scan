//
//  ScanView.swift
//  Room Scan
//
//  The scanning screen: camera stage, live measurement HUD and controls.
//

import SwiftUI
import UIKit

enum ScanViewportLayout: String, CaseIterable, Identifiable {
    case camera
    case split
    case model3D

    var id: String { rawValue }

    var title: String {
        switch self {
        case .camera: return "Camera"
        case .split: return "Split"
        case .model3D: return "3D"
        }
    }

    var icon: String {
        switch self {
        case .camera: return "camera"
        case .split: return "rectangle.split.1x2"
        case .model3D: return "cube"
        }
    }
}

struct ScanView: View {

    @ObservedObject var engine: ScanEngine
    @EnvironmentObject private var library: ScanLibrary

    @State private var showModel = false
    @State private var sharePayload: SharePayload?
    @State private var showLibrary = false
    @State private var shareFailed = false
    @State private var sweep = false
    @State private var justSaved = false
    @State private var viewportLayout: ScanViewportLayout = .camera
    @State private var liveStyle: LiveDisplayStyle = .mesh

    var body: some View {
        ZStack {
            Theme.inkDeep.ignoresSafeArea()
            stage
            vignette
            interface
            liveInset
            if case .refining(let progress) = engine.phase {
                refiningOverlay(progress: progress)
                    .transition(.opacity)
            }
        }
        .background(Theme.ink)
        .animation(.spring(response: 0.45, dampingFraction: 0.9), value: engine.phase)
        .animation(.spring(response: 0.35, dampingFraction: 0.85), value: viewportLayout)
        .fullScreenCover(isPresented: $showModel) {
            if let snapshot = engine.snapshot {
                Scene3DView(snapshot: snapshot)
            }
        }
        .sheet(item: $sharePayload) { payload in
            ActivityView(items: payload.items)
        }
        .sheet(isPresented: $showLibrary) {
            LibraryView()
                .environmentObject(library)
        }
        .alert("Couldn't export this scan", isPresented: $shareFailed) {
            Button("OK", role: .cancel) {}
        }
        .onAppear { sweep = true }
        .onChange(of: engine.phase) { _, phase in
            if phase == .scanning { sweep = true }
        }
    }

    /// The compact live 3D inset shown only when in full-screen Camera layout.
    @ViewBuilder private var liveInset: some View {
        if engine.usesCamera && engine.phase == .scanning && viewportLayout == .camera {
            VStack {
                HStack {
                    Spacer(minLength: 0)
                    LiveReconstructionView(engine: engine, style: liveStyle, isExpanded: false)
                        .onTapGesture {
                            viewportLayout = .split
                        }
                        .padding(.top, 98)
                        .padding(.trailing, 16)
                }
                Spacer(minLength: 0)
            }
            .transition(.opacity)
        }
    }

    private func refiningOverlay(progress: Double) -> some View {
        ZStack {
            Color.black.opacity(0.68).ignoresSafeArea()
            VStack(spacing: 14) {
                ProgressView(value: min(max(progress, 0.02), 1.0))
                    .progressViewStyle(.linear)
                    .tint(Theme.cyan)
                    .frame(width: 210)
                Text("Refining 3D Reconstruction")
                    .font(.system(size: 15, weight: .semibold, design: .rounded))
                    .foregroundStyle(Theme.body)
                Text("\(Theme.percent(progress)) · Smoothing mesh, pruning outliers & projecting textures")
                    .font(.system(size: 11, weight: .regular, design: .rounded))
                    .foregroundStyle(Theme.faint)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 260)
            }
            .padding(22)
            .glassPanel(cornerRadius: 24)
        }
    }

    // MARK: - Stage

    @ViewBuilder private var stage: some View {
        if engine.usesCamera && engine.phase == .scanning {
            switch viewportLayout {
            case .camera:
                ARStageView(engine: engine)
                    .ignoresSafeArea()
            case .split:
                VStack(spacing: 2) {
                    ARStageView(engine: engine)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .clipped()
                    LiveReconstructionView(engine: engine, style: liveStyle, isExpanded: true)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .clipped()
                }
                .ignoresSafeArea()
            case .model3D:
                LiveReconstructionView(engine: engine, style: liveStyle, isExpanded: true)
                    .ignoresSafeArea()
            }
        } else {
            PreviewStageView(points: stagePoints, generation: stageGeneration)
                .ignoresSafeArea()
        }
    }

    private var stagePoints: [ScanPoint] {
        if let snapshot = engine.snapshot { return snapshot.points }
        if !engine.overlayPoints.isEmpty { return engine.overlayPoints }
        return DemoRoom.shared.preview
    }

    private var stageGeneration: Int {
        var value = engine.phase == .scanning ? 1 : 0
        if engine.snapshot != nil { value += 2 }
        return value
    }

    private var vignette: some View {
        LinearGradient(
            stops: [
                Gradient.Stop(color: .black.opacity(0.62), location: 0),
                Gradient.Stop(color: .black.opacity(0.12), location: 0.30),
                Gradient.Stop(color: .black.opacity(0.0), location: 0.56),
                Gradient.Stop(color: .black.opacity(0.84), location: 1)
            ],
            startPoint: .top,
            endPoint: .bottom
        )
        .ignoresSafeArea()
        .allowsHitTesting(false)
    }

    // MARK: - Interface

    private var interface: some View {
        VStack(spacing: 0) {
            header
            Spacer(minLength: 8)
            reticleBlock
            Spacer(minLength: 8)
            footer
        }
        .padding(.horizontal, 20)
        .padding(.top, 10)
        .padding(.bottom, 14)
    }

    private var header: some View {
        HStack(alignment: .top, spacing: 10) {
            circleButton(icon: "square.grid.2x2", enabled: true) {
                showLibrary = true
            }

            VStack(alignment: .leading, spacing: 4) {
                Theme.caption("Room Scan")
                HStack(spacing: 6) {
                    Text(engine.mode.title)
                    Text("·")
                    Text(Theme.duration(engine.elapsed))
                        .monospacedDigit()
                }
                .font(.system(size: 14, weight: .semibold, design: .rounded))
                .foregroundStyle(Theme.dim)
                if engine.usesCamera {
                    Text("\(engine.mode.detail) · \(engine.qualityTier.label)")
                        .font(.system(size: 9.5, weight: .medium, design: .rounded))
                        .foregroundStyle(engine.mode == .lidar ? Theme.cyan : Theme.mint)
                }
            }
            Spacer(minLength: 0)
            statusPill
        }
    }

    private var statusPill: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(statusColor)
                .frame(width: 6, height: 6)
                .shadow(color: statusColor.opacity(0.8), radius: 5)
            Text(engine.statusLabel)
                .font(.system(size: 11, weight: .medium, design: .rounded))
                .foregroundStyle(Theme.dim)
        }
        .padding(.horizontal, 11)
        .padding(.vertical, 7)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(Color.white.opacity(0.1), lineWidth: 0.5))
    }

    private var statusColor: Color {
        switch engine.phase {
        case .idle: return Theme.cyan
        case .scanning: return engine.trackingReady ? Theme.mint : Theme.amber
        case .refining: return Theme.sky
        case .finished: return Theme.mint
        case .blocked: return Theme.amber
        }
    }

    private var reticleBlock: some View {
        VStack(spacing: 16) {
            if viewportLayout == .camera || !engine.usesCamera {
                ZStack {
                    ReticleShape()
                        .stroke(
                            Color.white.opacity(engine.phase == .scanning ? 0.72 : 0.42),
                            style: StrokeStyle(lineWidth: 1.4, lineCap: .round, lineJoin: .round)
                        )
                        .shadow(color: .black.opacity(0.35), radius: 6)

                    if engine.phase == .scanning {
                        Rectangle()
                            .fill(Theme.sweepGradient)
                            .frame(width: 106, height: 1.6)
                            .blur(radius: 0.6)
                            .offset(y: sweep ? 50 : -50)
                            .animation(
                                .easeInOut(duration: 2.2).repeatForever(autoreverses: true),
                                value: sweep
                            )
                            .mask(
                                RoundedRectangle(cornerRadius: 18, style: .continuous)
                                    .frame(width: 104, height: 104)
                            )
                    }

                    Circle()
                        .fill(Color.white.opacity(0.85))
                        .frame(width: 3.5, height: 3.5)
                }
                .frame(width: 148, height: 148)
            }

            Text(hint)
                .font(.system(size: 13, weight: .medium, design: .rounded))
                .foregroundStyle(Theme.dim)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 18)
                .padding(.vertical, 8)
                .background(.ultraThinMaterial, in: Capsule())
                .overlay(Capsule().strokeBorder(Color.white.opacity(0.08), lineWidth: 0.5))
                .animation(.easeInOut(duration: 0.3), value: hint)
        }
    }

    private var hint: String {
        if let guidance = engine.trackingGuidance, !guidance.isEmpty {
            return guidance
        }
        switch engine.phase {
        case .idle: return "Walk around and point the camera at the room"
        case .scanning: return "Keep moving smoothly — multiple viewpoints build sharper geometry"
        case .refining: return "Refining geometry & projecting camera textures..."
        case .finished: return "Scan complete"
        case .blocked: return "Camera access is needed to scan"
        }
    }

    // MARK: - Footer

    private var footer: some View {
        VStack(spacing: 10) {
            if engine.usesCamera && engine.phase == .scanning {
                liveControlsBar
            }

            if let snapshot = engine.snapshot {
                resultCard(snapshot)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }

            if let reason = blockedReason {
                blockedCard(reason)
                    .transition(.opacity)
            }

            metrics
            controls
        }
    }

    private var liveControlsBar: some View {
        HStack(spacing: 8) {
            // Viewport layout switcher: Camera / Split / Full 3D
            HStack(spacing: 4) {
                ForEach(ScanViewportLayout.allCases) { layout in
                    Button {
                        viewportLayout = layout
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: layout.icon)
                                .font(.system(size: 10, weight: .semibold))
                            Text(layout.title)
                                .font(.system(size: 10.5, weight: .semibold, design: .rounded))
                        }
                        .foregroundStyle(viewportLayout == layout ? Color.black.opacity(0.85) : Theme.dim)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 6)
                        .background {
                            if viewportLayout == layout {
                                Capsule().fill(Theme.accentGradient)
                            }
                        }
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(3)
            .glassPanel(cornerRadius: 18)

            Spacer(minLength: 0)

            // Live 3D style picker (Mesh / Points / Wire / Coverage)
            Menu {
                ForEach(LiveDisplayStyle.allCases) { style in
                    Button {
                        liveStyle = style
                    } label: {
                        Label(style.title, systemImage: liveStyle == style ? "checkmark" : "cube")
                    }
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "square.3.layers.3d")
                        .font(.system(size: 10, weight: .semibold))
                    Text(liveStyle.title)
                        .font(.system(size: 10.5, weight: .semibold, design: .rounded))
                }
                .foregroundStyle(Theme.body)
                .padding(.horizontal, 11)
                .padding(.vertical, 7)
                .glassPanel(cornerRadius: 18)
            }
        }
    }

    private var blockedReason: String? {
        if case .blocked(let reason) = engine.phase { return reason }
        return nil
    }

    private func blockedCard(_ reason: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Image(systemName: "video.slash")
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(Theme.amber)
                VStack(alignment: .leading, spacing: 2) {
                    Text(reason)
                        .font(.system(size: 13, weight: .semibold, design: .rounded))
                        .foregroundStyle(Theme.body)
                    Text("Allow the camera in Settings, or try a preview scan")
                        .font(.system(size: 11, weight: .regular, design: .rounded))
                        .foregroundStyle(Theme.faint)
                }
                Spacer(minLength: 0)
            }

            HStack(spacing: 8) {
                Button("Open Settings") { openSettings() }
                    .buttonStyle(QuietButtonStyle())
                Button("Preview scan") { engine.startPreviewScan() }
                    .buttonStyle(QuietButtonStyle())
            }
        }
        .padding(14)
        .glassPanel(cornerRadius: 20)
    }

    private var metrics: some View {
        HStack(spacing: 0) {
            metric("Points", Theme.compact(engine.pointCount))
            divider
            metric("Surfaces", engine.surfaceCount > 0 ? Theme.compact(engine.surfaceCount) : "—")
            divider
            metric("Coverage", Theme.percent(engine.coverage))
            divider
            metric("Time", Theme.duration(engine.elapsed))
        }
        .padding(.vertical, 11)
        .glassPanel(cornerRadius: 20)
    }

    private func metric(_ title: String, _ value: String) -> some View {
        VStack(spacing: 3) {
            Text(title.uppercased())
                .font(.system(size: 8.5, weight: .semibold, design: .rounded))
                .tracking(1.2)
                .foregroundStyle(Theme.faint)
            Text(value)
                .font(.system(size: 16, weight: .semibold, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(Theme.body)
                .contentTransition(.numericText())
        }
        .frame(maxWidth: .infinity)
    }

    private var divider: some View {
        Rectangle()
            .fill(Color.white.opacity(0.08))
            .frame(width: 0.5, height: 24)
    }

    private var controls: some View {
        HStack {
            circleButton(icon: "cube.transparent", enabled: engine.snapshot != nil) {
                openModel()
            }
            Spacer()
            scanButton
            Spacer()
            circleButton(icon: "square.and.arrow.up", enabled: engine.snapshot != nil) {
                share()
            }
        }
        .padding(.horizontal, 10)
    }

    private var scanButton: some View {
        Button(action: toggleScan) {
            ZStack {
                Circle()
                    .strokeBorder(Color.white.opacity(0.14), lineWidth: 1)
                    .frame(width: 88, height: 88)

                Circle()
                    .trim(from: 0, to: engine.phase == .scanning ? max(0.02, engine.coverage) : 1)
                    .stroke(
                        Theme.accentGradient,
                        style: StrokeStyle(lineWidth: 3, lineCap: .round)
                    )
                    .rotationEffect(.degrees(-90))
                    .frame(width: 88, height: 88)
                    .shadow(color: Theme.cyan.opacity(0.5), radius: 9)
                    .opacity(engine.phase == .scanning ? 1 : 0.4)

                Circle()
                    .fill(Theme.accentGradient)
                    .frame(width: 66, height: 66)
                    .shadow(color: Theme.cyan.opacity(0.35), radius: 18)

                Image(systemName: scanSymbol)
                    .font(.system(size: engine.phase == .scanning ? 22 : 24, weight: .semibold))
                    .foregroundStyle(Color.black.opacity(0.82))
            }
        }
        .buttonStyle(.plain)
        .disabled(engine.isRefining)
        .opacity(engine.isRefining ? 0.55 : 1.0)
        .accessibilityLabel(scanLabel)
    }

    private var scanSymbol: String {
        switch engine.phase {
        case .scanning: return "stop.fill"
        case .refining: return "hourglass"
        case .finished: return "arrow.clockwise"
        case .idle, .blocked: return "viewfinder"
        }
    }

    private var scanLabel: String {
        switch engine.phase {
        case .scanning: return "Stop scan"
        case .refining: return "Refining scan"
        case .finished: return "Start a new scan"
        case .idle, .blocked: return "Start scan"
        }
    }

    private func circleButton(icon: String, enabled: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.system(size: 17, weight: .medium))
                .foregroundStyle(enabled ? Theme.body : Color.white.opacity(0.22))
                .frame(width: 52, height: 52)
                .background(.ultraThinMaterial, in: Circle())
                .overlay(Circle().strokeBorder(Color.white.opacity(0.1), lineWidth: 0.5))
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
    }

    private func resultCard(_ snapshot: ScanSnapshot) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Theme.caption(justSaved ? "Saved to library" : "Scan captured")
                Text(snapshot.sizeLabel)
                    .font(.system(size: 14, weight: .semibold, design: .rounded))
                    .foregroundStyle(Theme.body)
                Text("\(Theme.grouped(snapshot.pointCount)) points · \(Theme.grouped(snapshot.triangleCount)) triangles")
                    .font(.system(size: 11, weight: .regular, design: .rounded))
                    .foregroundStyle(Theme.faint)
            }
            Spacer(minLength: 0)
            Button(action: save) {
                Image(systemName: justSaved ? "checkmark" : "square.and.arrow.down")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(justSaved ? Theme.cyan : Theme.dim)
                    .frame(width: 38, height: 38)
                    .background(.ultraThinMaterial, in: Circle())
                    .overlay(Circle().strokeBorder(Color.white.opacity(0.1), lineWidth: 0.5))
            }
            .buttonStyle(.plain)
            .disabled(justSaved)
            Button(action: openModel) {
                HStack(spacing: 6) {
                    Image(systemName: "cube.transparent")
                        .font(.system(size: 12, weight: .semibold))
                    Text("View 3D")
                        .font(.system(size: 13, weight: .semibold, design: .rounded))
                }
                .foregroundStyle(Color.black.opacity(0.85))
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(Capsule().fill(Theme.accentGradient))
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .glassPanel(cornerRadius: 20)
    }

    private func save() {
        guard let snapshot = engine.snapshot, !justSaved else { return }
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        library.add(snapshot)
        withAnimation(.spring(response: 0.35, dampingFraction: 0.8)) {
            justSaved = true
        }
    }

    // MARK: - Actions

    private func toggleScan() {
        let feedback = UIImpactFeedbackGenerator(style: .soft)
        feedback.prepare()

        if engine.phase == .scanning {
            feedback.impactOccurred()
            engine.stop()
        } else {
            justSaved = false
            feedback.impactOccurred()
            engine.start()
        }
    }

    private func openModel() {
        guard engine.snapshot != nil else { return }
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        showModel = true
    }

    private func share() {
        guard let snapshot = engine.snapshot else { return }
        do {
            let items = try ScanExporter.write(snapshot)
            guard !items.isEmpty else { shareFailed = true; return }
            sharePayload = SharePayload(items: items)
        } catch {
            shareFailed = true
        }
    }

    private func openSettings() {
        guard let url = URL(string: UIApplication.openSettingsURLString) else { return }
        UIApplication.shared.open(url)
    }
}

// MARK: - Pieces

struct ReticleShape: Shape {
    var arm: CGFloat = 20

    func path(in rect: CGRect) -> Path {
        var path = Path()
        let box = rect.insetBy(dx: 0.8, dy: 0.8)
        let length = min(arm, min(box.width, box.height) * 0.28)

        path.move(to: CGPoint(x: box.minX, y: box.minY + length))
        path.addLine(to: CGPoint(x: box.minX, y: box.minY))
        path.addLine(to: CGPoint(x: box.minX + length, y: box.minY))

        path.move(to: CGPoint(x: box.maxX - length, y: box.minY))
        path.addLine(to: CGPoint(x: box.maxX, y: box.minY))
        path.addLine(to: CGPoint(x: box.maxX, y: box.minY + length))

        path.move(to: CGPoint(x: box.maxX, y: box.maxY - length))
        path.addLine(to: CGPoint(x: box.maxX, y: box.maxY))
        path.addLine(to: CGPoint(x: box.maxX - length, y: box.maxY))

        path.move(to: CGPoint(x: box.minX + length, y: box.maxY))
        path.addLine(to: CGPoint(x: box.minX, y: box.maxY))
        path.addLine(to: CGPoint(x: box.minX, y: box.maxY - length))

        return path
    }
}

struct QuietButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .semibold, design: .rounded))
            .foregroundStyle(Theme.body)
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Color.white.opacity(configuration.isPressed ? 0.16 : 0.08), in: Capsule())
            .overlay(Capsule().strokeBorder(Color.white.opacity(0.1), lineWidth: 0.5))
    }
}

#Preview {
    ScanView(engine: ScanEngine())
        .environmentObject(ScanLibrary())
        .preferredColorScheme(.dark)
}
