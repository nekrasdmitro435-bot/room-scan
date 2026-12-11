//
//  ScanLibrary.swift
//  Room Scan
//
//  Saves finished scans on the device so they reopen after quitting the app.
//  Metadata is kept next to a small thumbnail so the library loads fast; the
//  full reconstruction is decoded from disk only when a scan is opened.
//

import Foundation
import os

// MARK: - Metadata

struct ScanMeta: Identifiable, Codable {
    let id: UUID
    var name: String
    let createdAt: Date
    let modeTitle: String
    let modeDetail: String
    let pointCount: Int
    let triangleCount: Int
    let duration: TimeInterval
    let sizeLabel: String
    var thumbnailJPEG: Data?

    var durationLabel: String {
        let total = Int(max(duration, 0).rounded())
        return String(format: "%d:%02d", total / 60, total % 60)
    }
}

/// What gets written to disk: one record's full reconstruction.
struct PersistedScan: Codable {
    let id: UUID
    let name: String
    let snapshot: ScanSnapshot
}

// MARK: - Library

final class ScanLibrary: ObservableObject {

    @Published private(set) var records: [ScanMeta] = []
    @Published private(set) var lastError: String?

    private let directory: URL
    private let codec = Codec()
    private let ioQueue = DispatchQueue(label: "roomscan.library.io", qos: .userInitiated)
    private let logger = Logger(subsystem: "com.organizationName.Room-Scan", category: "ScanLibrary")

    /// Opens the library in the given folder (tests) or the app's Documents folder.
    init(directory: URL? = nil) {
        let base = directory
            ?? FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
                .appendingPathComponent("Room Scans", isDirectory: true)
        self.directory = base
        do {
            try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        } catch {
            logger.error("Failed to create scan directory: \(error.localizedDescription)")
            lastError = "Could not initialize scan storage."
        }
        reload()
    }

    // MARK: - Queries

    func reload() {
        let files: [URL]
        do {
            files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        } catch {
            logger.error("Failed to list scan directory: \(error.localizedDescription)")
            records = []
            return
        }
        var loaded: [ScanMeta] = []
        for url in files where url.lastPathComponent.hasSuffix(".meta.plist") {
            do {
                let data = try Data(contentsOf: url)
                let meta = try codec.decoder().decode(ScanMeta.self, from: data)
                loaded.append(meta)
            } catch {
                logger.warning("Skipping corrupted scan metadata at \(url.lastPathComponent): \(error.localizedDescription)")
            }
        }
        records = loaded.sorted { $0.createdAt > $1.createdAt }
    }

    func snapshot(for meta: ScanMeta) -> ScanSnapshot? {
        let url = scanURL(meta.id)
        do {
            let data = try Data(contentsOf: url)
            let persisted = try codec.decoder().decode(PersistedScan.self, from: data)
            return persisted.snapshot
        } catch {
            logger.error("Failed to load scan \(meta.id.uuidString): \(error.localizedDescription)")
            DispatchQueue.main.async { self.lastError = "Could not open scan \"\(meta.name)\"." }
            return nil
        }
    }

    // MARK: - Changes

    @discardableResult
    func add(_ snapshot: ScanSnapshot, name: String? = nil) -> ScanMeta {
        let id = UUID()
        let label = name?.isEmpty == false ? name! : "Room · " + snapshot.createdAt.formatted(date: .omitted, time: .shortened)
        let meta = ScanMeta(
            id: id,
            name: label,
            createdAt: snapshot.createdAt,
            modeTitle: snapshot.mode.title,
            modeDetail: snapshot.mode.detail,
            pointCount: snapshot.pointCount,
            triangleCount: snapshot.triangleCount,
            duration: snapshot.duration,
            sizeLabel: snapshot.sizeLabel,
            thumbnailJPEG: ScanThumbnail.jpegData(snapshot)
        )

        let snapshotURL = scanURL(id)
        let metaURL = metaURL(id)
        ioQueue.async { [weak self] in
            guard let self else { return }
            do {
                let persisted = PersistedScan(id: id, name: meta.name, snapshot: snapshot)
                let snapData = try self.codec.encoder().encode(persisted)
                try snapData.write(to: snapshotURL, options: .atomic)
                let metaData = try self.codec.encoder().encode(meta)
                try metaData.write(to: metaURL, options: .atomic)
            } catch {
                self.logger.error("Failed to persist scan \(id.uuidString): \(error.localizedDescription)")
                DispatchQueue.main.async { self.lastError = "Failed to save scan to disk." }
            }
        }

        records.insert(meta, at: 0)
        objectWillChange.send()
        return meta
    }

    func rename(id: UUID, to name: String) {
        guard let index = records.firstIndex(where: { $0.id == id }) else { return }
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let finalName = trimmed.isEmpty ? records[index].name : trimmed
        records[index].name = finalName
        let updatedMeta = records[index]
        objectWillChange.send()
        ioQueue.async { [weak self] in
            guard let self else { return }
            do {
                let metaData = try self.codec.encoder().encode(updatedMeta)
                try metaData.write(to: self.metaURL(id), options: .atomic)
                if let snapshot = self.snapshot(for: updatedMeta) {
                    let persisted = try self.codec.encoder().encode(PersistedScan(id: id, name: finalName, snapshot: snapshot))
                    try persisted.write(to: self.scanURL(id), options: .atomic)
                }
            } catch {
                self.logger.error("Failed to rename scan \(id.uuidString): \(error.localizedDescription)")
                DispatchQueue.main.async { self.lastError = "Failed to save renamed scan." }
            }
        }
    }

    func delete(id: UUID) {
        records.removeAll { $0.id == id }
        objectWillChange.send()
        let files = [scanURL(id), metaURL(id)]
        ioQueue.async { [weak self] in
            for url in files {
                if FileManager.default.fileExists(atPath: url.path) {
                    do {
                        try FileManager.default.removeItem(at: url)
                    } catch {
                        self?.logger.error("Failed to delete \(url.lastPathComponent): \(error.localizedDescription)")
                    }
                }
            }
        }
    }

    /// Waits for any queued disk writes to complete (used in automated tests).
    func flushPendingWrites() {
        ioQueue.sync {}
    }

    // MARK: - Paths

    private func scanURL(_ id: UUID) -> URL {
        directory.appendingPathComponent("\(id.uuidString).scan.plist")
    }

    private func metaURL(_ id: UUID) -> URL {
        directory.appendingPathComponent("\(id.uuidString).meta.plist")
    }
}

// MARK: - Codec

private struct Codec {
    func encoder() -> PropertyListEncoder {
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        return encoder
    }

    func decoder() -> PropertyListDecoder {
        PropertyListDecoder()
    }
}