//
//  USDZWriter.swift
//  Room Scan
//
//  Writes the reconstruction as a spec-compliant USDZ archive (AR Quick Look
//  friendly): a valid USDA mesh with bound UsdPreviewSurface + UsdPrimvarReader
//  for vertex colours inside a 64-byte-aligned uncompressed zip container.
//

import Foundation

enum USDZWriter {

    enum WriteError: Error {
        case notEnoughGeometry
    }

    /// Writes `RoomScan-<stamp>.usdz` into `folder`, preserving vertex colours.
    static func write(_ snapshot: ScanSnapshot, to folder: URL, stamp: String) throws -> URL {
        let triangleCount = snapshot.meshPositions.count / 9
        guard triangleCount > 0, snapshot.meshColors.count == snapshot.meshPositions.count else {
            throw WriteError.notEnoughGeometry
        }

        let url = folder.appendingPathComponent("RoomScan-\(stamp).usdz")
        let usda = usdaText(snapshot)
        guard let archive = zip(singleFileNamed: "RoomScan.usda", containingText: usda), !archive.isEmpty else {
            throw WriteError.notEnoughGeometry
        }
        try archive.write(to: url, options: .atomic)
        return url
    }

    /// Valid USDA 1.0 text with bound vertex-color preview shader for Apple AR Quick Look.
    static func usdaText(_ snapshot: ScanSnapshot) -> String {
        let triangleCount = snapshot.meshPositions.count / 9
        let vertexCount = triangleCount * 3

        var points = snapshot.meshPositions
        var colors = snapshot.meshColors

        var faceCounts = ""
        var indices = ""
        faceCounts.reserveCapacity(triangleCount * 2)
        indices.reserveCapacity(vertexCount * 6)
        for i in 0..<triangleCount {
            if i > 0 { faceCounts += "," }
            faceCounts += "3"
        }
        for i in 0..<vertexCount {
            if i > 0 { indices += "," }
            indices += "\(i)"
        }

        for i in colors.indices {
            colors[i] = min(max(colors[i], 0), 1)
            points[i] = min(max(points[i], -100), 100)
        }

        var pointsText = ""
        pointsText.reserveCapacity(vertexCount * 28)
        var offset = 0
        while offset + 2 < points.count {
            if offset > 0 { pointsText += "," }
            pointsText += String(format: "(%.4f, %.4f, %.4f)", points[offset], points[offset + 1], points[offset + 2])
            offset += 3
        }

        var colorsText = ""
        colorsText.reserveCapacity(vertexCount * 22)
        offset = 0
        while offset + 2 < colors.count {
            if offset > 0 { colorsText += "," }
            colorsText += String(format: "(%.3f, %.3f, %.3f)", colors[offset], colors[offset + 1], colors[offset + 2])
            offset += 3
        }

        return """
        #usda 1.0
        (
            doc = "Room Scan"
            defaultPrim = "RoomScan"
            metersPerUnit = 1
            upAxis = "Y"
        )

        def Xform "RoomScan"
        {
            def Mesh "Reconstruction" (
                prepend apiSchemas = ["MaterialBindingAPI"]
            )
            {
                uniform token subdivisionScheme = "none"
                int[] faceVertexCounts = [\(faceCounts)]
                int[] faceVertexIndices = [\(indices)]
                color3f[] primvars:displayColor = [\(colorsText)] (
                    interpolation = "vertex"
                )
                point3f[] points = [\(pointsText)]
                rel material:binding = </RoomScan/Reconstruction/Material>

                def Material "Material"
                {
                    token outputs:surface.connect = </RoomScan/Reconstruction/Material/PBRShader.outputs:surface>

                    def Shader "VertexColorReader"
                    {
                        uniform token info:id = "UsdPrimvarReader_float3"
                        token inputs:varname = "displayColor"
                        float3 outputs:result
                    }

                    def Shader "PBRShader"
                    {
                        uniform token info:id = "UsdPreviewSurface"
                        color3f inputs:diffuseColor.connect = </RoomScan/Reconstruction/Material/VertexColorReader.outputs:result>
                        float inputs:roughness = 0.88
                        float inputs:metallic = 0.02
                        token outputs:surface
                    }
                }
            }
        }
        """
        + "\n"
    }

    // MARK: - 64-byte aligned uncompressed ZIP (USDZ specification compliant)

    /// Stores one file at the archive's root with 64-byte payload alignment as required by USDZ.
    static func zip(singleFileNamed name: String, containingText text: String) -> Data? {
        let data = Data(text.utf8)
        let crc = crc32(data)
        let nameBytes = [UInt8](name.utf8)
        let dosTime = dosDateTime()
        let size = UInt32(data.count)

        // Compute extra-field padding so `data` begins on an exact 64-byte boundary.
        let baseHeaderSize = 30 + nameBytes.count
        let remainder = baseHeaderSize % 64
        let extraPad = remainder == 0 ? 0 : (64 - remainder)
        let extraBytes = [UInt8](repeating: 0, count: extraPad)

        var archive = Data()
        archive.append(localHeader(
            nameLength: nameBytes.count,
            extraBytes: extraBytes,
            crc: crc,
            size: size,
            dosTime: dosTime,
            name: nameBytes
        ))
        archive.append(data)

        let centralOffset = UInt32(archive.count)
        let centralDirectory = centralHeader(
            nameLength: nameBytes.count,
            crc: crc,
            size: size,
            dosTime: dosTime,
            name: nameBytes,
            offset: 0
        )
        archive.append(centralDirectory)
        let centralSize = UInt32(centralDirectory.count)

        archive.append(Data([
            0x50, 0x4B, 0x05, 0x06,
            0x00, 0x00, 0x00, 0x00,
            0x01, 0x00, 0x01, 0x00,
            UInt8(truncatingIfNeeded: centralOffset), UInt8(truncatingIfNeeded: centralOffset >> 8),
            UInt8(truncatingIfNeeded: centralOffset >> 16), UInt8(truncatingIfNeeded: centralOffset >> 24),
            UInt8(truncatingIfNeeded: centralSize), UInt8(truncatingIfNeeded: centralSize >> 8),
            UInt8(truncatingIfNeeded: centralSize >> 16), UInt8(truncatingIfNeeded: centralSize >> 24),
            0x00, 0x00
        ]))
        return archive
    }

    private static func localHeader(
        nameLength: Int,
        extraBytes: [UInt8],
        crc: UInt32,
        size: UInt32,
        dosTime: UInt32,
        name: [UInt8]
    ) -> Data {
        var data = Data()
        func le16(_ value: UInt16) {
            data.append(UInt8(truncatingIfNeeded: value))
            data.append(UInt8(truncatingIfNeeded: value >> 8))
        }
        func le32(_ value: UInt32) {
            data.append(UInt8(truncatingIfNeeded: value))
            data.append(UInt8(truncatingIfNeeded: value >> 8))
            data.append(UInt8(truncatingIfNeeded: value >> 16))
            data.append(UInt8(truncatingIfNeeded: value >> 24))
        }
        data.append(contentsOf: [0x50, 0x4B, 0x03, 0x04])
        le16(20) // version needed
        le16(0)  // flags
        le16(0)  // method: store
        le32(dosTime)
        le32(crc)
        le32(size)
        le32(size)
        le16(UInt16(nameLength))
        le16(UInt16(extraBytes.count))
        data.append(contentsOf: name)
        data.append(contentsOf: extraBytes)
        return data
    }

    private static func centralHeader(
        nameLength: Int,
        crc: UInt32,
        size: UInt32,
        dosTime: UInt32,
        name: [UInt8],
        offset: UInt32
    ) -> Data {
        var data = Data()
        func le16(_ value: UInt16) {
            data.append(UInt8(truncatingIfNeeded: value))
            data.append(UInt8(truncatingIfNeeded: value >> 8))
        }
        func le32(_ value: UInt32) {
            data.append(UInt8(truncatingIfNeeded: value))
            data.append(UInt8(truncatingIfNeeded: value >> 8))
            data.append(UInt8(truncatingIfNeeded: value >> 16))
            data.append(UInt8(truncatingIfNeeded: value >> 24))
        }
        data.append(contentsOf: [0x50, 0x4B, 0x01, 0x02])
        le16(20) // version made by
        le16(20) // version needed
        le16(0)  // flags
        le16(0)  // method: store
        le32(dosTime)
        le32(crc)
        le32(size)
        le32(size)
        le16(UInt16(nameLength))
        le16(0)  // extra
        le16(0)  // comment
        le16(0)  // disk number
        le16(0)  // internal attrs
        le32(0)  // external attrs
        le32(offset)
        data.append(contentsOf: name)
        return data
    }

    private static func dosDateTime() -> UInt32 {
        (0x0021 << 16) | 0
    }

    // MARK: - CRC32

    private static let crcTable: [UInt32] = {
        var table = [UInt32](repeating: 0, count: 256)
        for index in 0..<256 {
            var value = UInt32(index)
            for _ in 0..<8 {
                value = (value & 1) == 1 ? (0xEDB88320 ^ (value >> 1)) : (value >> 1)
            }
            table[index] = value
        }
        return table
    }()

    private static func crc32(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xFFFFFFFF
        for byte in data {
            crc = crcTable[Int((crc ^ UInt32(byte)) & 0xFF)] ^ (crc >> 8)
        }
        return crc ^ 0xFFFFFFFF
    }
}
