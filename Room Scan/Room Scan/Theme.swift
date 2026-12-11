//
//  Theme.swift
//  Room Scan
//
//  Shared colour, type and surface language for the app.
//

import SwiftUI

enum Theme {
    // Surfaces
    static let ink = Color(red: 0.016, green: 0.024, blue: 0.051)
    static let inkDeep = Color(red: 0.008, green: 0.012, blue: 0.030)
    static let hairline = Color.white.opacity(0.12)

    // Accents
    static let cyan = Color(red: 0.18, green: 0.85, blue: 0.96)
    static let sky = Color(red: 0.30, green: 0.62, blue: 1.00)
    static let violet = Color(red: 0.58, green: 0.43, blue: 0.99)
    static let mint = Color(red: 0.31, green: 0.92, blue: 0.77)
    static let amber = Color(red: 1.00, green: 0.72, blue: 0.36)
    static let rose = Color(red: 0.96, green: 0.53, blue: 0.80)

    // Type colours
    static let body = Color.white
    static let dim = Color.white.opacity(0.72)
    static let faint = Color.white.opacity(0.50)

    static let accentGradient = LinearGradient(
        colors: [cyan, violet],
        startPoint: .topLeading,
        endPoint: .bottomTrailing
    )

    static let sweepGradient = LinearGradient(
        colors: [cyan.opacity(0), cyan.opacity(0.9), violet.opacity(0)],
        startPoint: .leading,
        endPoint: .trailing
    )

    static func caption(_ text: String) -> some View {
        Text(text.uppercased())
            .font(.system(size: 9, weight: .semibold, design: .rounded))
            .tracking(1.6)
            .foregroundStyle(Theme.faint)
    }

    static func compact(_ value: Int) -> String {
        if value >= 1_000_000 {
            return String(format: "%.1fM", Double(value) / 1_000_000)
        }
        if value >= 1_000 {
            return String(format: "%.1fk", Double(value) / 1_000)
        }
        return "\(value)"
    }

    static func grouped(_ value: Int) -> String {
        let formatter = NumberFormatter()
        formatter.numberStyle = .decimal
        formatter.groupingSeparator = ","
        return formatter.string(from: NSNumber(value: value)) ?? "\(value)"
    }

    static func percent(_ value: Double) -> String {
        "\(Int((min(max(value, 0), 1) * 100).rounded()))%"
    }

    static func duration(_ seconds: TimeInterval) -> String {
        let total = Int(max(seconds, 0).rounded())
        return String(format: "%d:%02d", total / 60, total % 60)
    }

    static func measurement(_ metres: Float) -> String {
        String(format: "%.1f m", metres)
    }
}

// MARK: - Glass panels

private struct GlassPanel: ViewModifier {
    var radius: CGFloat

    func body(content: Content) -> some View {
        content
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: radius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .strokeBorder(Color.white.opacity(0.10), lineWidth: 0.5)
            )
    }
}

extension View {
    func glassPanel(cornerRadius: CGFloat = 22) -> some View {
        modifier(GlassPanel(radius: cornerRadius))
    }
}
