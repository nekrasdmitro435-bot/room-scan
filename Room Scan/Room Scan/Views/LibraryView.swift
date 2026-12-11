//
//  LibraryView.swift
//  Room Scan
//
//  Saved scans: a grid of cards with a rendered thumbnail, newest first.
//  Rename with a long press, delete with a swipe, tap to open in 3D.
//

import SwiftUI
import UIKit

struct LibraryView: View {

    @EnvironmentObject private var library: ScanLibrary
    @Environment(\.dismiss) private var dismiss

    @State private var opened: OpenedScan?
    @State private var deleteTarget: ScanMeta?
    @State private var renameTarget: ScanMeta?
    @State private var renameText = ""

    private let columns = [
        GridItem(.flexible(), spacing: 12),
        GridItem(.flexible(), spacing: 12)
    ]

    var body: some View {
        NavigationStack {
            ZStack {
                Theme.inkDeep.ignoresSafeArea()

                if library.records.isEmpty {
                    emptyState
                } else {
                    ScrollView(showsIndicators: false) {
                        LazyVGrid(columns: columns, spacing: 12) {
                            ForEach(library.records) { record in
                                card(record)
                            }
                        }
                        .padding(.horizontal, 18)
                        .padding(.top, 8)
                        .padding(.bottom, 24)
                    }
                }
            }
            .navigationTitle("Scan Library")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .font(.system(size: 14, weight: .semibold, design: .rounded))
                        .foregroundStyle(Theme.cyan)
                }
            }
        }
        .preferredColorScheme(.dark)
        .fullScreenCover(item: $opened) { scan in
            Scene3DView(snapshot: scan.snapshot, title: scan.record.name)
        }
        .alert("Delete Scan?", isPresented: Binding(
            get: { deleteTarget != nil },
            set: { if !$0 { deleteTarget = nil } }
        ), presenting: deleteTarget) { record in
            Button("Delete", role: .destructive) {
                library.delete(id: record.id)
            }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("The reconstruction can't be recovered.")
        }
        .alert("Rename Scan", isPresented: Binding(
            get: { renameTarget != nil },
            set: { if !$0 { renameTarget = nil } }
        ), presenting: renameTarget) { record in
            TextField("Name", text: $renameText)
            Button("Save") {
                library.rename(id: record.id, to: renameText)
            }
            Button("Cancel", role: .cancel) {}
        }
    }

    private var emptyState: some View {
        VStack(spacing: 12) {
            Image(systemName: "square.grid.2x2")
                .font(.system(size: 30, weight: .light))
                .foregroundStyle(Theme.faint)
            Text("No saved scans yet")
                .font(.system(size: 15, weight: .semibold, design: .rounded))
                .foregroundStyle(Theme.body)
            Text("Finish a scan and tap Save to keep it here.")
                .font(.system(size: 12, weight: .regular, design: .rounded))
                .foregroundStyle(Theme.faint)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 40)
        }
    }

    private func card(_ record: ScanMeta) -> some View {
        Button {
            open(record)
        } label: {
            VStack(alignment: .leading, spacing: 8) {
                thumbnail(record)
                    .aspectRatio(1, contentMode: .fit)
                    .frame(maxWidth: .infinity)
                    .background(Color.black.opacity(0.25), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.08), lineWidth: 0.5)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))

                VStack(alignment: .leading, spacing: 2) {
                    Text(record.name)
                        .font(.system(size: 13, weight: .semibold, design: .rounded))
                        .foregroundStyle(Theme.body)
                        .lineLimit(1)
                    Text("\(record.modeTitle) · \(record.sizeLabel)")
                        .font(.system(size: 10, weight: .regular, design: .rounded))
                        .foregroundStyle(Theme.faint)
                        .lineLimit(1)
                    Text(record.createdAt.formatted(date: .abbreviated, time: .shortened))
                        .font(.system(size: 9, weight: .regular, design: .rounded))
                        .foregroundStyle(Theme.faint)
                }
            }
            .padding(10)
            .glassPanel(cornerRadius: 20)
        }
        .buttonStyle(.plain)
        .swipeActions(edge: .trailing, allowsFullSwipe: true) {
            Button(role: .destructive) {
                deleteTarget = record
            } label: {
                Label("Delete", systemImage: "trash")
            }
        }
        .contextMenu {
            Button {
                renameText = record.name
                renameTarget = record
            } label: {
                Label("Rename", systemImage: "pencil")
            }
            Button(role: .destructive) {
                deleteTarget = record
            } label: {
                Label("Delete", systemImage: "trash")
            }
        }
    }

    @ViewBuilder
    private func thumbnail(_ record: ScanMeta) -> some View {
        if let data = record.thumbnailJPEG, let image = UIImage(data: data) {
            Image(uiImage: image)
                .resizable()
                .scaledToFill()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            Image(systemName: "cube.transparent")
                .font(.system(size: 24, weight: .light))
                .foregroundStyle(Theme.faint)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func open(_ record: ScanMeta) {
        guard let snapshot = library.snapshot(for: record) else { return }
        opened = OpenedScan(record: record, snapshot: snapshot)
    }
}

private struct OpenedScan: Identifiable {
    let id = UUID()
    let record: ScanMeta
    let snapshot: ScanSnapshot
}

#Preview {
    LibraryView()
        .environmentObject(ScanLibrary())
}