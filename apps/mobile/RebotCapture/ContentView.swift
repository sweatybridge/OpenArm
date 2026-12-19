/* Header, stage, log, footer: the phone.html layout in SwiftUI. */
import SwiftUI
import RebotCore

struct ContentView: View {
    @EnvironmentObject var model: AppModel
    @State private var showSettings = false
    @State private var showMore = false
    @State private var showHelp = false
    @State private var logExpanded = false

    var body: some View {
        VStack(spacing: 0) {
            header
            StageView()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            logPane
            footer
        }
        .background(Theme.bg.ignoresSafeArea())
        .preferredColorScheme(.dark)
        .sheet(isPresented: $showSettings) {
            SettingsView()
                .environmentObject(model)
                .environmentObject(model.settings)
        }
        .onAppear {
            if model.needsSetup { showSettings = true }
        }
    }

    // MARK: header

    private var header: some View {
        VStack(spacing: 8) {
            HStack(spacing: 8) {
                Circle()
                    .fill(model.hostOK ? Theme.good : Theme.bad)
                    .frame(width: 9, height: 9)
                    .shadow(color: (model.hostOK ? Theme.good : Theme.bad).opacity(0.25), radius: 3)
                Text("B601")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundColor(Theme.ink)
                camSlotSegment
                Spacer(minLength: 4)
                Text(model.serverText)
                    .font(.system(size: 12.5))
                    .foregroundColor(Theme.dim)
                    .lineLimit(1)
                Button {
                    showSettings = true
                } label: {
                    Image(systemName: "gearshape")
                        .foregroundColor(Theme.dim)
                }
            }
            chipsRow
        }
        .padding(.horizontal, 14)
        .padding(.top, 10)
        .padding(.bottom, 8)
        .background(Theme.panel)
        .overlay(Rectangle().frame(height: 1).foregroundColor(Theme.line), alignment: .bottom)
    }

    private var camSlotSegment: some View {
        HStack(spacing: 2) {
            camSlotButton(key: "cam1", title: "Cam 1")
            camSlotButton(key: "cam2", title: "Cam 2")
        }
        .padding(2)
        .background(Theme.segBG)
        .clipShape(Capsule())
        .overlay(Capsule().stroke(Theme.line, lineWidth: 1))
    }

    private func camSlotButton(key: String, title: String) -> some View {
        let active = model.cameraKey == key
        return Button {
            Task { await model.selectCameraSlot(key) }
        } label: {
            Text(title)
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundColor(active ? Theme.segActiveInk : Theme.dim)
                .padding(.horizontal, 9)
                .padding(.vertical, 3)
                .background(active ? Theme.segActiveBG : Color.clear)
                .clipShape(Capsule())
        }
        .buttonStyle(.plain)
        .disabled(model.busy)
    }

    private var chipsRow: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                if !model.cameraOn {
                    Chip(text: "camera off", plain: true)
                } else {
                    if let size = model.camera.frameSize {
                        Chip(text: "\(size.width)x\(size.height)", plain: true)
                    }
                    Chip(text: "60 fps", plain: true)
                    Chip(text: "ARKit", plain: true)
                    let tracking = model.trackingStatus
                    Chip(text: "tracking: " + tracking, warn: tracking != "normal", plain: tracking == "normal")
                    if model.cameraMode == "handheld" {
                        let anchorLabel: String = {
                            if model.anchor == nil { return "Anchor: none" }
                            if let tagID = model.anchoredTagID { return "Re-anchor · #\(tagID)" }
                            return "Re-anchor"
                        }()
                        Chip(text: anchorLabel,
                             on: model.anchor != nil, warn: model.anchor == nil,
                             disabled: model.reanchoring) {
                            Task { await model.reanchor(manual: true) }
                        }
                    }
                    if model.liveState == "connected" {
                        Chip(text: "LIVE", on: true)
                    }
                    if model.calib {
                        Chip(text: "calib \(model.calibCount)", on: true)
                    }
                }
                if model.liveUnavailable {
                    Chip(text: "live disabled on host", plain: true)
                }
                HeightBadge(text: model.heightLabel, adjusting: model.adjusting)
            }
        }
    }

    // MARK: collapsible log

    private var logPane: some View {
        Group {
            if logExpanded {
                ScrollView {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(model.lines) { line in
                            logRow(line, singleLine: false)
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 6)
                }
                .frame(maxHeight: 180)
                .fixedSize(horizontal: false, vertical: true)
            } else if let latest = model.lines.first {
                logRow(latest, singleLine: true)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 6)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.panel)
        .overlay(Rectangle().frame(height: 1).foregroundColor(Theme.line), alignment: .top)
        .contentShape(Rectangle())
        .onTapGesture {
            withAnimation(.easeInOut(duration: 0.18)) {
                logExpanded.toggle()
            }
        }
    }

    private func logRow(_ line: LogLine, singleLine: Bool) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Text(line.time)
                .font(.system(size: 12))
                .monospacedDigit()
                .foregroundColor(Color(red: 0x62 / 255, green: 0x6d / 255, blue: 0x7d / 255))
            Text(line.text)
                .font(.system(size: 12))
                .foregroundColor(color(for: line.kind))
                .lineLimit(singleLine ? 1 : nil)
                .truncationMode(.tail)
            Spacer(minLength: 0)
        }
    }

    private func color(for kind: LogKind) -> Color {
        switch kind {
        case .plain: return Theme.dim
        case .good: return Theme.good
        case .warn: return Theme.warn
        case .bad: return Theme.bad
        }
    }

    // MARK: footer

    private var showMarkerActions: Bool {
        model.calib || !model.markers.isEmpty || model.viaMode
    }

    private var shotDisabled: Bool {
        if model.calib { return model.busy || !model.cameraOn }
        return model.busy || !model.cameraOn || model.locating || model.markers.isEmpty
    }

    private var shotTitle: String {
        if model.calib { return model.busy ? "Sending..." : "Capture" }
        if model.busy && model.busyAction != "undo" {
            return model.busyText.isEmpty ? "Planning..." : model.busyText
        }
        return "Move arm"
    }

    private var undoTitle: String {
        if model.busy && model.busyAction == "undo" {
            return model.busyText.isEmpty ? "Planning..." : model.busyText
        }
        return "Undo"
    }

    private var streamButtonTitle: String {
        if model.starting { return "Starting..." }
        return model.cameraOn ? "Stop streaming" : "Start streaming"
    }

    private var footer: some View {
        VStack(spacing: 8) {
            if showMarkerActions {
                HStack(spacing: 8) {
                    Button {
                        if model.calib {
                            Task { await model.capture() }
                        } else {
                            Task { await model.moveArm() }
                        }
                    } label: {
                        Text(shotTitle)
                            .font(.system(size: 16, weight: .semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 13)
                            .background(shotDisabled ? Theme.chipBG : Theme.accent)
                            .foregroundColor(shotDisabled ? Theme.dim : Theme.primaryInk)
                            .clipShape(RoundedRectangle(cornerRadius: 12))
                            .overlay(
                                RoundedRectangle(cornerRadius: 12)
                                    .stroke(shotDisabled ? Theme.line : Theme.accent, lineWidth: 1)
                            )
                    }
                    .disabled(shotDisabled)
                    .opacity(shotDisabled ? 0.4 : 1)

                    if !model.calib {
                        Button {
                            Task { await model.undoSequence() }
                        } label: {
                            Text(undoTitle)
                                .font(.system(size: 15, weight: .medium))
                                .padding(.horizontal, 13)
                                .padding(.vertical, 10)
                                .background(Theme.chipBG)
                                .foregroundColor(shotDisabled ? Theme.dim : Theme.ink)
                                .clipShape(RoundedRectangle(cornerRadius: 12))
                                .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.line, lineWidth: 1))
                        }
                        .disabled(shotDisabled)
                        .opacity(shotDisabled ? 0.4 : 1)

                        Chip(text: "Via: " + (model.viaMode ? "on" : "off"),
                             on: model.viaMode,
                             disabled: model.busy) {
                            model.toggleViaMode()
                        }

                        Chip(text: "Clear", disabled: model.busy || model.markers.isEmpty) {
                            if let removed = model.clearLastMarker() {
                                model.log("cleared \(removed)", .warn)
                            } else {
                                model.log(model.locating ? "still locating a marker" : "no markers to clear", .warn)
                            }
                        }
                    }
                }
            }

            HStack(spacing: 8) {
                Button {
                    if model.cameraOn {
                        Task { await model.stopCamera() }
                    } else {
                        Task { await model.startCamera(autoPublish: true) }
                    }
                } label: {
                    Text(streamButtonTitle)
                        .font(.system(size: 16, weight: .semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 13)
                        .background(model.starting ? Theme.chipBG : (model.cameraOn ? Theme.stopBG : Theme.accent))
                        .foregroundColor(model.starting ? Theme.dim : (model.cameraOn ? Theme.stopInk : Theme.primaryInk))
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12)
                                .stroke(model.starting ? Theme.line : (model.cameraOn ? Theme.stopBorder : Theme.accent), lineWidth: 1)
                        )
                }
                .disabled(model.starting || model.busy)
                .opacity((model.starting || model.busy) ? 0.4 : 1)

                Button {
                    withAnimation(.easeInOut(duration: 0.16)) {
                        showMore.toggle()
                    }
                } label: {
                    Text(showMore ? "✕ Close" : "⋯ More")
                        .font(.system(size: 15, weight: .medium))
                        .padding(.horizontal, 13)
                        .padding(.vertical, 13)
                        .background(Theme.chipBG)
                        .foregroundColor(Theme.ink)
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.line, lineWidth: 1))
                }
            }

            if showMore {
                VStack(alignment: .leading, spacing: 8) {
                    MoreDrawerChips()

                    DisclosureGroup(isExpanded: $showHelp) {
                        VStack(alignment: .leading, spacing: 4) {
                            helpLine("1. Tripod streaming (default). Pick Cam 1 or Cam 2 at the top and tap Start streaming to publish to /live in one tap.")
                            helpLine("2. Handheld tapping. Point at a base tag (4x4_50 IDs 0–7, vertical or flat) once to anchor; ARKit tracking then carries the pose. Tap the table to place numbered markers; drag up/down to set arm height. Marker actions appear automatically once a marker is placed.")
                            helpLine("3. Move arm runs markers in order (amber odd = close, green even = open); Undo replays them in reverse. Via adds pass-through waypoints to the last marker; Clear removes the last adjustment, via, or pin.")
                            helpLine("4. Fixed camera / Depth anchor / Calibration. Switch between handheld tag and fixed rig, use Depth anchor on LiDAR devices when no tag is visible, toggle Reach or Gripper orientation, or enable Calibration mode right here in More.")
                        }
                        .padding(.top, 6)
                    } label: {
                        Text("How to use").font(.system(size: 12.5)).foregroundColor(Theme.dim)
                    }
                    .tint(Theme.dim)
                }
                .padding(.top, 8)
                .overlay(Rectangle().frame(height: 1).foregroundColor(Theme.line), alignment: .top)
            }
        }
        .padding(.horizontal, 14)
        .padding(.top, 10)
        .padding(.bottom, 10)
        .background(Theme.panel)
        .overlay(Rectangle().frame(height: 1).foregroundColor(Theme.line), alignment: .top)
    }

    private func helpLine(_ text: String) -> some View {
        Text(text).font(.system(size: 12.5)).foregroundColor(Theme.dim)
    }
}

/// The toggle chip row inside the More drawer, wrapped like the page's flex-wrap.
struct MoreDrawerChips: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        FlowLayout(spacing: 6) {
            Chip(text: "Camera: " + (model.cameraMode == "fixed" ? "fixed rig" : "handheld tag"),
                 on: model.cameraMode == "fixed") { model.toggleCameraMode() }
            if CameraController.supportsDepthAnchor {
                Chip(text: "Depth anchor",
                     disabled: !model.cameraOn || model.cameraMode != "handheld" || model.busy) {
                    model.beginDepthAnchor()
                }
            }
            Chip(text: "Reach: " + (model.reachOn ? "on" : "off"), on: model.reachOn) { model.toggleReach() }
            Chip(text: "Gripper: " + (model.topDown ? "top-down" : "horizontal"), on: model.topDown) {
                model.toggleGripperMode()
            }
            Chip(text: "Live preview: " + (model.liveUnavailable ? "unavailable" : model.liveState),
                 on: model.liveState == "connected",
                 disabled: model.liveUnavailable) {
                Task { await model.toggleLive() }
            }
            Chip(text: "Calibration mode: " + (model.calib ? "on" : "off"), on: model.calib) { model.toggleCalibration() }
            if model.cameraOn {
                Chip(text: "Restart camera", disabled: model.busy || model.starting) {
                    Task { await model.restartCamera() }
                }
            }
        }
    }
}

/// Minimal flow layout: rows of chips that wrap at the container edge.
struct FlowLayout: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var x: CGFloat = 0, y: CGFloat = 0, rowHeight: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > 0 && x + size.width > maxWidth {
                x = 0
                y += rowHeight + spacing
                rowHeight = 0
            }
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
        return CGSize(width: maxWidth == .infinity ? x : maxWidth, height: y + rowHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX, y = bounds.minY, rowHeight: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > bounds.minX && x + size.width > bounds.maxX {
                x = bounds.minX
                y += rowHeight + spacing
                rowHeight = 0
            }
            subview.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(size))
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
    }
}
