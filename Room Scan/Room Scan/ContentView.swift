//
//  ContentView.swift
//  Room Scan
//

import SwiftUI

struct ContentView: View {

    @StateObject private var engine = ScanEngine()
    @StateObject private var library = ScanLibrary()

    var body: some View {
        ScanView(engine: engine)
            .environmentObject(library)
            .preferredColorScheme(.dark)
    }
}

#Preview {
    ContentView()
}
