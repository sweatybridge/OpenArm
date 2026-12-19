/* The native counterpart of phone.html's inline script, on ARKit: one owner
 * for the host connection, the camera, the base anchor, the markers, the
 * height and the log.
 *
 * ARKit replaces the page's per-frame tag pose and its optional EKF: world
 * tracking carries the pose continuously; the ArUco solve anchors (and
 * periodically re-anchors) ARKit's world frame to the arm base.
 */
import Foundation
import SwiftUI
import Combine
import RebotCore

enum LogKind: String {
    case plain = "", good, warn, bad
}

struct LogLine: Identifiable {
    let id = UUID()
    let time: String
    let text: String
    let kind: LogKind
}

struct ViaPoint: Identifiable {
    let id = UUID()
    var u: Double
    var v: Double
    var pixel: [Double]
    var tip: [Double]
}

struct OriginalMarker {
    var tip: [Double]
    var pixel: [Double]
    var u: Double
    var v: Double
    var radius: Double
}

struct SequenceMarker: Identifiable {
    let id = UUID()
    var u: Double
    var v: Double
    var pixel: [Double]
    var target: TipTarget
    var radius: Double
    var vias: [ViaPoint] = []
    var adjusted = false
    var original: OriginalMarker?
}

@MainActor
final class AppModel: ObservableObject {
    let settings = SettingsStore()
    let camera = CameraController()
    let whip = WhipPublisher()

    // host
    @Published var health: Health?
    @Published var hostOK = false
    @Published var serverText = "connecting"
    @Published var lastHealthError = ""
    var modeInitialized = false
    var rigFingerprint: String?
    private var lastLoggedHealthError = ""
    private var settingsProbeTask: Task<Void, Never>?

    // camera / mode / stream slot
    @Published var cameraOn = false
    @Published var starting = false
    @Published var cameraMode = "handheld"
    @Published var cameraKey: String = SettingsStore.loadCameraSlot()

    // base anchor: T_base_world, from the ArUco solve against one ARFrame
    // (or the LiDAR depth fit, AppModel+Depth.swift)
    @Published var anchor: Mat4?
    @Published var anchoredTagID: Int?
    @Published var anchoredTagMode = ""
    @Published var anchorSource = ""
    @Published var depthTapPending = false
    @Published var reanchoring = false
    var reanchorTask: Task<Void, Never>?
    var lastReanchorFrameTimestamp: TimeInterval = 0
    var anchorLogged = false

    // markers
    @Published var markers: [SequenceMarker] = []
    @Published var locating = false
    @Published var viaMode = false
    var markerGeneration = 0
    static let maxMarkers = 10
    static let maxVias = 5

    // height & gripper orientation
    @Published var height = 0.04
    @Published var adjusting = false
    @Published var topDown = false
    var savedHeight: (horizontal: Double?, vertical: Double?) = (nil, nil)
    var heightMin = 0.0
    var heightMax = 0.60
    var heightTouched = false
    static let heightStep = 0.005
    static let heightPerPx = 0.0015
    static let tapSlopPx = 10.0

    // calibration / busy
    @Published var calib = false
    @Published var calibCount = 0
    @Published var busy = false
    @Published var busyText = ""
    @Published var busyAction = ""

    // reach
    @Published var reachOn = false
    @Published var reachBand: ReachBand?
    @Published var reachError = ""
    var bandTask: Task<Void, Never>?
    var bandKey = ""
    var heightCoalesce: Task<Void, Never>?

    // live preview
    @Published var liveState = "off"

    // log
    @Published var lines: [LogLine] = []

    // config cache (/reach.json), one loader like reach-config.js
    var config: ReachConfig?
    var configTask: Task<ReachConfig, Error>?
    var configGeneration = 0

    private(set) var api: APIClient?
    private var healthTask: Task<Void, Never>?
    private var cancellables: Set<AnyCancellable> = []

    init() {
        rebuildAPI()
        settings.objectWillChange
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in self?.settingsChanged() }
            .store(in: &cancellables)
        camera.onFrame = { [weak whip] buffer, angle in whip?.feed(buffer, angle: angle) }
        whip.onState = { [weak self] state in self?.liveStateChanged(state) }
        log("set the host to https://<host>:8443 in Settings; the dot turns green when the host answers")
        healthTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.healthTick()
                try? await Task.sleep(nanoseconds: 5_000_000_000)
            }
        }
    }

    func log(_ text: String, _ kind: LogKind = .plain) {
        let formatter = DateFormatter()
        formatter.dateFormat = "HH:mm:ss"
        lines.insert(LogLine(time: formatter.string(from: Date()), text: text, kind: kind), at: 0)
        if lines.count > 8 { lines.removeLast(lines.count - 8) }
    }

    // MARK: settings / api

    private func settingsChanged() {
        // objectWillChange fires before the value lands; rebuild next runloop
        // and re-probe /health after a short debounce so typing a URL settles.
        DispatchQueue.main.async { [self] in
            rebuildAPI()
            invalidateConfig()
            modeInitialized = false
            rigFingerprint = nil
            health = nil
            lastLoggedHealthError = ""
            settingsProbeTask?.cancel()
            settingsProbeTask = Task { [weak self] in
                try? await Task.sleep(nanoseconds: 350_000_000)
                guard !Task.isCancelled else { return }
                await self?.healthTick()
            }
        }
    }

    func probeHostNow() async {
        settingsProbeTask?.cancel()
        lastLoggedHealthError = ""
        await healthTick()
    }

    private func rebuildAPI() {
        api?.invalidate()
        if let base = settings.baseURL {
            api = APIClient(base: base, token: settings.token, ca: settings.caCertificate)
        } else {
            api = nil
        }
    }

    var whipEndpointName: String { cameraKey == "cam2" ? "whip2" : "whip" }
    var whipEndpointPath: String { cameraKey == "cam2" ? "/whip2" : "/whip" }
    var liveUnavailable: Bool { (health?.whipDisabled(for: cameraKey) ?? false) && liveState == "off" }

    var needsSetup: Bool { settings.baseURL == nil }

    // MARK: health loop

    private func healthTick() async {
        guard let api else {
            hostOK = false
            serverText = "set the host"
            lastHealthError = ""
            return
        }
        do {
            let data = try await api.health()
            health = data
            if !modeInitialized, let mode = data.effectiveMode(for: cameraKey) {
                modeInitialized = true
                setCameraMode(mode, announce: false)
            }
            let fingerprint = data.rigInfo(for: cameraKey)?.fingerprint ?? ""
            if rigFingerprint == nil {
                rigFingerprint = fingerprint
            } else if fingerprint != rigFingerprint {
                rigFingerprint = fingerprint
                invalidateConfig()
                if reachOn { Task { await applyReach() } }
            }
            let planeZ = data.planeZ ?? 0
            let defaultH = topDown
                ? (data.verticalHoverM ?? 0.0)
                : (data.hoverM ?? 0.04)
            let minZ = topDown
                ? (data.verticalMinZ ?? (planeZ + defaultH))
                : (data.minZ ?? data.hoverM ?? 0.04)
            setHeightRange(min: max(0, minZ - planeZ), max: 0.60)
            adoptHeight(defaultH)
            hostOK = true
            lastHealthError = ""
            lastLoggedHealthError = ""
            serverText = "host ok" + (data.latest.map { " / " + String($0.suffix(6)) } ?? "")
        } catch {
            // Ignore cancellation caused by rebuilding the API client mid-edit.
            if let urlErr = error as? URLError, urlErr.code == .cancelled { return }
            let reason = "\(error)"
            hostOK = false
            lastHealthError = reason
            serverText = reason.hasPrefix("TLS") ? "TLS untrusted" : "host unreachable"
            if reason != lastLoggedHealthError {
                lastLoggedHealthError = reason
                log("host check: \(reason)", .warn)
            }
        }
    }

    // MARK: camera mode

    func setCameraMode(_ mode: String, announce: Bool) {
        let fixed = mode == "fixed"
        cameraMode = fixed ? "fixed" : "handheld"
        if cameraOn {
            if fixed { stopReanchorLoop() } else { startReanchorLoop() }
        }
        if reachOn { Task { await applyReach() } }
        guard announce else { return }
        log(fixed
            ? "fixed camera: markers use the rig fitted from /live"
            : "handheld: anchor on the base tag once; ARKit tracking carries the pose", .warn)
    }

    func toggleCameraMode() {
        guard !busy else { return log("wait for the sequence to finish", .warn) }
        setCameraMode(cameraMode == "fixed" ? "handheld" : "fixed", announce: true)
        depthTapPending = false
        clearMarkers()
    }

    // MARK: camera slot & start / stop

    func selectCameraSlot(_ nextSlot: String) async {
        let normalized = nextSlot == "cam2" ? "cam2" : "cam1"
        guard normalized != cameraKey else { return }
        guard !busy else { return log("wait for the sequence to finish", .warn) }
        let wasPublishing = whip.active
        if wasPublishing {
            await stopLive()
        }
        cameraKey = normalized
        SettingsStore.saveCameraSlot(normalized)
        modeInitialized = false
        rigFingerprint = nil
        invalidateConfig()
        if cameraOn, let size = camera.frameSize {
            await publishOrientation(angle: CameraController.interfaceAngle(), size: [size.width, size.height])
        }
        if reachOn {
            await applyReach()
        }
        log("stream slot set to \(cameraKey) (\(whipEndpointPath))", .good)
        Task { await probeHostNow() }
        if wasPublishing {
            await startLive()
        }
    }

    func stopCamera() async {
        guard !busy else { return log("wait for the sequence to finish", .warn) }
        clearMarkers()
        await stopLive()
        stopReanchorLoop()
        camera.stop()
        cameraOn = false
        anchor = nil
        anchoredTagID = nil
        anchoredTagMode = ""
        anchorSource = ""
        anchorLogged = false
        depthTapPending = false
        UIApplication.shared.isIdleTimerDisabled = false
        log("camera stopped")
    }

    func restartCamera() async {
        guard !busy else { return log("wait for the sequence to finish", .warn) }
        await startCamera(autoPublish: whip.active)
    }

    func startCamera(autoPublish: Bool = true) async {
        guard !busy else { return log("wait for the sequence to finish", .warn) }
        starting = true
        defer { starting = false }
        if cameraOn {
            clearMarkers()
            await stopLive()
            stopReanchorLoop()
            camera.stop()
            cameraOn = false
            anchor = nil
            anchoredTagID = nil
            anchoredTagMode = ""
            anchorSource = ""
            anchorLogged = false
            depthTapPending = false
        }
        do {
            try await camera.start()
            cameraOn = true
            UIApplication.shared.isIdleTimerDisabled = true
            if let size = camera.frameSize {
                log("ARKit camera ready: \(size.width)x\(size.height), intrinsics from ARKit", .good)
                await publishOrientation(angle: CameraController.interfaceAngle(), size: [size.width, size.height])
            }
            startReanchorLoop()
            if reachOn { await applyReach() }
            if autoPublish && !(health?.whipDisabled(for: cameraKey) ?? false) && api != nil {
                await startLive()
            }
        } catch {
            cameraOn = false
            UIApplication.shared.isIdleTimerDisabled = false
            log("\(error)", .bad)
        }
    }

    private func publishOrientation(angle: Int, size: [Int]) async {
        guard let api else { return }
        do {
            try await api.publishOrientation(camera: cameraKey, angle: angle, size: size)
            log("orientation published (\(cameraKey)): \(angle) deg, \(size[0])x\(size[1])")
        } catch {
            log("could not publish the orientation: \(error)", .warn)
        }
    }

    var trackingStatus: String {
        guard let frame = camera.currentFrame else { return "no frame" }
        return camera.trackingText(frame)
    }

    // MARK: height & gripper mode

    func setHeightRange(min minimum: Double, max maximum: Double) {
        if minimum.isFinite { heightMin = max(0.0, minimum) }
        if maximum.isFinite { heightMax = max(heightMin, maximum) }
        applyHeight(height)
    }

    func applyHeight(_ value: Double) {
        guard value.isFinite else { return }
        let snapped = (value / Self.heightStep).rounded() * Self.heightStep
        let next = max(heightMin, min(heightMax, snapped))
        if abs(next - height) < 1e-9 { return }
        height = next
        scheduleBandRecompute()
    }

    func setHeightLive(_ value: Double) {
        heightTouched = true
        applyHeight(value)
    }

    func adoptHeight(_ value: Double) {
        if !heightTouched { applyHeight(value) }
    }

    var heightLabel: String {
        Self.formatHeight(height)
    }

    static func formatHeight(_ meters: Double) -> String {
        let cm = (meters * 1000).rounded() / 10
        return (cm == cm.rounded() ? String(format: "%.0f", cm) : String(format: "%.1f", cm)) + " cm"
    }

    @discardableResult
    func setTopDownMode(_ nextTopDown: Bool, silent: Bool) -> Bool {
        if topDown == nextTopDown { return false }
        if topDown {
            savedHeight.vertical = height
        } else {
            savedHeight.horizontal = height
        }
        topDown = nextTopDown
        let planeZ = health?.planeZ ?? config?.planeZ ?? 0
        let modeDefault = topDown
            ? (health?.verticalHoverM ?? config?.verticalHoverM ?? 0.0)
            : (health?.hoverM ?? config?.hoverM ?? 0.04)
        let modeMinZ = topDown
            ? (health?.verticalMinZ ?? config?.verticalMinZ ?? (planeZ + modeDefault))
            : (health?.minZ ?? config?.minZ ?? (planeZ + modeDefault))
        setHeightRange(min: max(0, modeMinZ - planeZ), max: 0.60)
        let restored = topDown ? savedHeight.vertical : savedHeight.horizontal
        setHeightLive(restored ?? modeDefault)
        recomputeBandNow()
        if !silent {
            log(topDown
                ? "gripper: top-down orientation with vertical descend (height \(heightLabel))"
                : "gripper: horizontal orientation with front slide-in (height \(heightLabel))", .warn)
        }
        return true
    }

    func toggleGripperMode() {
        guard !busy else { return log("wait for the sequence to finish", .warn) }
        _ = setTopDownMode(!topDown, silent: false)
    }

    // MARK: markers & vias

    func toggleViaMode() {
        guard !busy else { return log("wait for the sequence to finish", .warn) }
        viaMode.toggle()
        log(viaMode
            ? "via mode: taps add pass-through points on the way to the last marker"
            : "via mode off: taps add markers again", .warn)
    }

    func clearMarkers() {
        markerGeneration += 1
        markers.removeAll()
    }

    /// Undo in reverse order: restore an auto-adjusted marker's original tap
    /// first; otherwise remove the last via of the last marker, then the marker.
    func clearLastMarker() -> String? {
        if locating || markers.isEmpty { return nil }
        markerGeneration += 1
        for i in stride(from: markers.count - 1, through: 0, by: -1) {
            if markers[i].adjusted, let orig = markers[i].original {
                markers[i].target.tip = orig.tip
                markers[i].radius = orig.radius
                markers[i].pixel = orig.pixel
                markers[i].target.pixel = orig.pixel
                markers[i].u = orig.u
                markers[i].v = orig.v
                markers[i].adjusted = false
                markers[i].original = nil
                return "adjustment on marker \(i + 1)"
            }
        }
        let lastIdx = markers.count - 1
        if !markers[lastIdx].vias.isEmpty {
            let viaIndex = markers[lastIdx].vias.count - 1
            markers[lastIdx].vias.removeLast()
            if markers[lastIdx].vias.isEmpty {
                markers[lastIdx].target.via = nil
            } else {
                markers[lastIdx].target.via = markers[lastIdx].vias.map(\.tip)
            }
            let letter = String(UnicodeScalar(97 + viaIndex)!)
            return "via \(letter) of marker \(markers.count)"
        }
        markers.removeLast()
        return "marker \(markers.count + 1)"
    }

    /// Snap a 1-based marker to a planner-verified reachable [x, y, z] tip,
    /// preserving `original` so Clear marker restores the user's tap first.
    func updateMarkerTip(_ markerNumber: Int, newTip: [Double]) -> (index: Int, tip: [Double])? {
        let idx = markerNumber - 1
        guard idx >= 0, idx < markers.count,
              newTip.count == 3, newTip.allSatisfy(\.isFinite) else { return nil }
        if markers[idx].original == nil {
            markers[idx].original = OriginalMarker(
                tip: markers[idx].target.tip,
                pixel: markers[idx].pixel,
                u: markers[idx].u,
                v: markers[idx].v,
                radius: markers[idx].radius)
        }
        markers[idx].target.tip = newTip
        markers[idx].radius = hypot(newTip[0], newTip[1])
        if let projected = projectImagePixel(newTip) {
            markers[idx].pixel = projected
            markers[idx].target.pixel = projected
            markers[idx].u = projected[0]
            markers[idx].v = projected[1]
        }
        markers[idx].adjusted = true
        return (idx + 1, newTip)
    }

    /// Preview-only auto-snap for planner refusal advice; never auto-executes.
    func applySequenceAdvice(_ advice: SequenceAdvice) -> String? {
        if advice.kind == "tip", let tip = advice.tip, tip.count == 3 {
            let markerIdx = advice.marker ?? 1
            guard let updated = updateMarkerTip(markerIdx, newTip: tip) else { return nil }
            var axisNote = ""
            if advice.toolAxis == "x+" || advice.toolAxis == "z-" {
                let wantTopDown = advice.toolAxis == "x+"
                if setTopDownMode(wantTopDown, silent: true) {
                    axisNote = " and switched to " + (wantTopDown ? "top-down" : "horizontal")
                }
            }
            let pt = updated.tip.map { String(format: "%.3f", $0) }.joined(separator: ", ")
            let dist = advice.distanceMm.map { $0.isFinite ? "\(Int($0.rounded())) mm " : "" } ?? ""
            return "Adjusted marker \(updated.index) by \(dist)to nearest reachable point [\(pt)] m\(axisNote) — check the pin and tap Move arm to run (or Clear to revert)"
        }
        if advice.kind == "tool_axis", advice.toolAxis == "x+" || advice.toolAxis == "z-" {
            let wantTopDown = advice.toolAxis == "x+"
            guard setTopDownMode(wantTopDown, silent: true) else { return nil }
            return "Switched gripper to \(wantTopDown ? "top-down" : "horizontal") (verified reachable for marker \(advice.marker ?? 1)) — tap Move arm to run"
        }
        return nil
    }

    // MARK: calibration mode

    func toggleCalibration() {
        guard !busy else { return log("wait for the sequence to finish", .warn) }
        calib.toggle()
        if calib {
            calibCount = 0
            log("calibration mode: fill the frame with the checkerboard, 15-20 poses (optional with ARKit intrinsics)", .warn)
        } else {
            log("calibration mode off: taps add markers again", .warn)
        }
    }

    func capture() async {
        guard !busy, cameraOn, let api else { return }
        busy = true
        defer { busy = false }
        guard let shot = camera.grabJPEG() else {
            return log("no frame yet; wait a moment and try again", .warn)
        }
        do {
            let meta = buildCaptureMeta(width: shot.width, height: shot.height)
            let metaData = try JSONSerialization.data(withJSONObject: meta)
            let response = try await api.capture(meta: metaData, jpeg: shot.data)
            calibCount += 1
            log("calibration shot \(calibCount) saved as \(response.id ?? "?")", .good)
        } catch {
            log("capture failed: \(error)", .bad)
        }
    }

    private func buildCaptureMeta(width: Int, height: Int) -> [String: Any] {
        let device = UIDevice.current
        let settingsDict: [String: Any] = [
            "width": width, "height": height, "frameRate": 60,
            "facingMode": "environment", "zoom": 1.0,
            "focusMode": "continuous", "exposureMode": "continuous",
            "deviceId": "arkit-back",
        ]
        return [
            "purpose": "calib",
            "capturedAt": ISO8601DateFormatter().string(from: Date()),
            "image_size": [width, height],
            "tap": NSNull(),
            "settings": settingsDict,
            "capabilities": [String: Any](),
            "device": [
                "ua": "RebotCapture/2.0 ARKit iOS \(device.systemVersion)",
                "platform": device.model,
                "dpr": UIScreen.main.scale,
            ],
            "orientation_deg": CameraController.interfaceAngle(),
            "locked": false,
        ]
    }

    // MARK: move arm / undo

    func moveArm() async {
        await startSequence(reverse: false)
    }

    func undoSequence() async {
        await startSequence(reverse: true)
    }

    func startSequence(reverse: Bool = false) async {
        guard !busy, cameraOn, !markers.isEmpty, let api else { return }
        let targets = reverse
            ? Locate.reverseTargets(markers.map(\.target))
            : markers.map(\.target)
        let options = topDown
            ? SequenceOptions(toolAxis: "x+", entry: "vertical")
            : SequenceOptions(toolAxis: "current", entry: "front")
        let prefix = reverse ? "undo: " : ""
        busy = true
        busyAction = reverse ? "undo" : "move"
        busyText = "Planning..."
        defer { busy = false; busyAction = ""; busyText = "" }
        do {
            let response = try await api.sequence(targets: targets, options: options)
            let plan = response.plan
            let summary = plan?.summary
            let count = summary?.markers ?? markers.count
            let countLabel = reverse ? "\(count) markers in reverse" : "\(count) markers"
            log("\(prefix)planned \(countLabel) · \(summary?.waypoints ?? 0) waypoints · \(String(format: "%.1f", summary?.durationS ?? 0)) s", .good)
            if response.execute != true {
                log("execution is off on the host; the trajectory is written to out/ only", .warn)
                return
            }
            guard let planID = plan?.id else {
                throw APIFailure(status: 0, message: "the plan has no id")
            }
            busyText = "Moving..."
            log("\(prefix)starting \(planID) on the arm", .warn)
            _ = try await api.execute(planID: planID)
            log((reverse ? "undo finished: " : "arm finished: ") + planID, .good)
        } catch let failure as APIFailure {
            if !reverse, let advice = failure.advice, let note = applySequenceAdvice(advice) {
                log(note, .warn)
                return
            }
            log((reverse ? "undo failed: " : "sequence failed: ") + failure.message, .bad)
        } catch {
            log((reverse ? "undo failed: " : "sequence failed: ") + "\(error)", .bad)
        }
    }

    // MARK: live preview

    func startLive() async {
        guard cameraOn else { return log("start the camera before publishing", .warn) }
        guard let api else { return log("set the host first", .warn) }
        guard !whip.active else { return }
        if health?.whipDisabled(for: cameraKey) ?? false {
            return log("live preview is disabled on the host", .warn)
        }
        let slot = cameraKey
        let endpointName = whipEndpointName
        let endpointPath = whipEndpointPath
        liveState = "starting"
        do {
            try await whip.start(api: api, endpoint: endpointName)
            log("publishing live preview to the host (\(slot) -> \(endpointPath))", .good)
        } catch {
            liveState = "off"
            log("live preview: \(error)", .warn)
            await whip.stop(api: api)
        }
    }

    func stopLive() async {
        await whip.stop(api: api)
        liveState = "off"
    }

    func toggleLive() async {
        guard cameraOn else { return log("start the camera before publishing", .warn) }
        guard api != nil else { return log("set the host first", .warn) }
        if whip.active {
            await stopLive()
            return
        }
        await startLive()
    }

    private func liveStateChanged(_ state: String) {
        liveState = state
        if state == "failed" {
            log("live preview failed: phone and host cannot reach each other (AP isolation?)", .bad)
            Task { await whip.stop(api: api) }
        } else if state == "closed" {
            Task { await whip.stop(api: api) }
        }
    }

    // MARK: scene phase

    func scenePhaseChanged(_ phase: ScenePhase) {
        if phase == .active {
            if cameraOn {
                UIApplication.shared.isIdleTimerDisabled = true
                camera.resumeIfNeeded()
                startReanchorLoop()
            }
        } else {
            stopReanchorLoop()
        }
    }
}
