/* Config loading, anchoring, in-app tap locate and the reach band on ARKit.
 *
 * Replaces reach-config.js / locate.js / reach.js / markers.js orchestration:
 * - the camera pose is ARKit world tracking, anchored to the base by one ArUco
 *   solve (T_base_world = T_base_cam_tag * inverse(T_world_cam));
 * - intrinsics come from ARCamera, so there is no calibration grid to turn
 *   back onto: ARFrame.displayTransform maps image pixels to the view;
 * - the reach band math (RebotCore.ArmModel) is unchanged.
 */
import Foundation
import SwiftUI
import ARKit
import RebotCore

extension AppModel {
    // MARK: config cache

    func invalidateConfig() {
        config = nil
        configTask = nil
        configGeneration += 1
    }

    func loadConfig() async throws -> ReachConfig {
        while true {
            if let config { return config }
            if let configTask { return try await configTask.value }
            guard let api else { throw APIFailure(status: 0, message: "set the host first") }
            let generation = configGeneration
            let task = Task { try await api.reachConfig() }
            configTask = task
            do {
                let loaded = try await task.value
                configTask = nil
                if generation != configGeneration { continue }
                config = loaded
                return loaded
            } catch {
                configTask = nil
                throw error
            }
        }
    }

    // MARK: base anchor (replaces the per-frame tag pose loop + EKF)

    /// Solve the tag in one ARFrame and tie ARKit's world to the arm base.
    /// Between solves, world tracking carries the pose; adaptive re-anchoring
    /// locks quickly (~10 Hz) before the first anchor and corrects VIO drift
    /// at ~2 Hz once anchored.
    func reanchor(manual: Bool) async {
        guard cameraOn, cameraMode == "handheld", !reanchoring else { return }
        guard let frame = camera.currentFrame else { return }
        guard camera.trackingIsNormal else {
            if manual { log("cannot anchor: ARKit tracking is \(camera.trackingText(frame))", .warn) }
            return
        }
        if !manual && frame.timestamp == lastReanchorFrameTimestamp { return }
        let config: ReachConfig
        do {
            config = try await loadConfig()
        } catch {
            if manual { log("cannot anchor: \(error)", .bad) }
            return
        }
        let markers = config.configuredMarkers()
        guard !markers.isEmpty else {
            if manual { log("handheld mode needs the base tag; fit a rig or switch camera mode", .bad) }
            return
        }
        let supported = ArucoEye.supportedMarkers(markers)
        guard !supported.isEmpty else {
            if manual { log("base tag pose needs 4x4_50 tag ids 0–7; fit a fixed rig instead", .bad) }
            return
        }
        reanchoring = true
        lastReanchorFrameTimestamp = frame.timestamp
        defer { reanchoring = false }
        let calibration = camera.calibration(frame)
        let worldFromCamera = camera.worldFromCamera(frame)
        let planeZ = config.planeZ
        let camera = self.camera
        let buffer = frame.capturedImage
        let fullW = CVPixelBufferGetWidth(buffer)
        let fullH = CVPixelBufferGetHeight(buffer)
        do {
            let eye: ArucoEyeResult = try await Task.detached(priority: .userInitiated) {
                // Hardware-accelerated vImage downscale to 960 px for fast detection,
                // then refine corners on a tight full-resolution crop only when found.
                guard let downscaled = camera.gray(from: buffer, maxDimension: 960) else {
                    throw APIFailure(status: 0, message: "the camera has no frame")
                }
                if let detected = ArucoEye.detect(downscaled: downscaled,
                                                  fullWidth: fullW, fullHeight: fullH,
                                                  calibration: calibration, markers: supported,
                                                  planeZ: planeZ,
                                                  cropProvider: { x0, y0, w, h in
                                                      camera.grayCrop(from: buffer, x0: x0, y0: y0, width: w, height: h)
                                                  }) {
                    return detected
                }
                throw APIFailure(status: 0, message: "the base tag is not in the frame")
            }.value
            anchor = M4.mul(eye.TBaseCam, M4.invert(worldFromCamera))
            anchoredTagID = eye.id
            anchoredTagMode = eye.mode
            anchorSource = "tag"
            if !anchorLogged || manual {
                anchorLogged = true
                log("base anchored (tag #\(eye.id) \(eye.mode)): ARKit tracking now carries the pose (re-anchors while a tag is visible)", .good)
            }
        } catch {
            if manual { log("anchor failed: \(error)", .bad) }
        }
    }

    func startReanchorLoop() {
        guard cameraOn, cameraMode == "handheld", reanchorTask == nil else { return }
        lastReanchorFrameTimestamp = 0
        reanchorTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, self.cameraOn, self.cameraMode == "handheld" else { break }
                await self.reanchor(manual: false)
                // Fast ~10 Hz polling until the initial anchor locks, then 2 Hz drift correction.
                let delayNs: UInt64 = self.anchor == nil ? 100_000_000 : 500_000_000
                try? await Task.sleep(nanoseconds: delayNs)
            }
        }
    }

    func stopReanchorLoop() {
        reanchorTask?.cancel()
        reanchorTask = nil
    }

    /// The pose the band, the pins and the taps use right now: T_base_cam.
    var displayPose: Mat4? {
        if cameraMode == "fixed" { return config?.fixedPose(for: cameraKey) }
        guard let anchor, let frame = camera.currentFrame, camera.trackingIsNormal else { return nil }
        // A paused session keeps the last frame; do not trust a stale one.
        guard ProcessInfo.processInfo.systemUptime - frame.timestamp < 0.5 else { return nil }
        return M4.mul(anchor, camera.worldFromCamera(frame))
    }

    // MARK: letterbox placement + ARKit display transform

    struct ContentBox {
        var left: Double, top: Double, width: Double, height: Double, scale: Double
    }

    func contentBox(stageSize: CGSize) -> ContentBox? {
        guard let frame = camera.currentFrame else { return nil }
        let size = camera.orientedSize(frame)
        let vw = Double(size.width), vh = Double(size.height)
        guard vw > 0, vh > 0, stageSize.width > 0, stageSize.height > 0 else { return nil }
        let scale = min(Double(stageSize.width) / vw, Double(stageSize.height) / vh)
        return ContentBox(left: (Double(stageSize.width) - vw * scale) / 2,
                          top: (Double(stageSize.height) - vh * scale) / 2,
                          width: vw * scale, height: vh * scale, scale: scale)
    }

    /// Image pixel -> stage point, through ARKit's own orientation mapping.
    func imageToStage(u: Double, v: Double, frame: ARFrame, box: ContentBox) -> CGPoint {
        let w = Double(CVPixelBufferGetWidth(frame.capturedImage))
        let h = Double(CVPixelBufferGetHeight(frame.capturedImage))
        let transform = frame.displayTransform(for: CameraController.interfaceOrientation(),
                                               viewportSize: CGSize(width: box.width, height: box.height))
        let normalized = CGPoint(x: u / w, y: v / h).applying(transform)
        return CGPoint(x: box.left + normalized.x * box.width,
                       y: box.top + normalized.y * box.height)
    }

    /// Stage point -> image pixel (the inverse mapping), nil outside the frame.
    func stageToImage(_ point: CGPoint, frame: ARFrame, box: ContentBox) -> (u: Double, v: Double)? {
        let w = Double(CVPixelBufferGetWidth(frame.capturedImage))
        let h = Double(CVPixelBufferGetHeight(frame.capturedImage))
        let transform = frame.displayTransform(for: CameraController.interfaceOrientation(),
                                               viewportSize: CGSize(width: box.width, height: box.height))
        let normalized = CGPoint(x: (Double(point.x) - box.left) / box.width,
                                 y: (Double(point.y) - box.top) / box.height)
            .applying(transform.inverted())
        let u = normalized.x * w
        let v = normalized.y * h
        if u < 0 || v < 0 || u > w || v > h { return nil }
        return ((u * 100).rounded() / 100, (v * 100).rounded() / 100)
    }

    // MARK: tap -> marker / via

    func addTap(at stagePoint: CGPoint, stageSize: CGSize) async {
        if viaMode {
            await addVia(at: stagePoint, stageSize: stageSize)
        } else {
            await addMarker(at: stagePoint, stageSize: stageSize)
        }
    }

    private func locateTap(at stagePoint: CGPoint, stageSize: CGSize) async throws -> (tapped: (u: Double, v: Double), tapHeight: Double, target: TipTarget)? {
        guard let frame = camera.currentFrame, let box = contentBox(stageSize: stageSize) else { return nil }
        if cameraMode == "handheld" {
            guard camera.trackingIsNormal else {
                log("not marking: ARKit tracking is \(camera.trackingText(frame))", .warn)
                return nil
            }
            guard anchor != nil else {
                log("not marking: point the camera at the base tag to anchor first", .warn)
                return nil
            }
        }
        guard let tapped = stageToImage(stagePoint, frame: frame, box: box) else { return nil }
        let tapHeight = height
        let generation = markerGeneration
        locating = true
        defer { locating = false }
        let config = try await loadConfig()
        let T: Mat4
        if cameraMode == "fixed" {
            guard let rig = config.fixedPose(for: cameraKey) else {
                throw APIFailure(status: 0, message: "fixed camera mode needs a fitted rig (\(cameraKey))")
            }
            T = rig
        } else {
            guard let pose = displayPose else {
                throw APIFailure(status: 0, message: "the base anchor or ARKit tracking was lost")
            }
            T = pose
        }
        if generation != markerGeneration { return nil }
        // ARKit intrinsics on this frame's grid: no distortion, no turns.
        let calibration = camera.calibration(frame)
        let size = camera.frameSize ?? (width: 0, height: 0)
        let target = try Locate.tipTarget(calibration: calibration, T: T,
                                          u: tapped.u, v: tapped.v, planeZ: config.planeZ,
                                          tapHeight: tapHeight, videoWidth: size.width,
                                          videoHeight: size.height, turn: 0)
        return (tapped, tapHeight, target)
    }

    func addMarker(at stagePoint: CGPoint, stageSize: CGSize) async {
        guard cameraOn else { return }
        if calib || busy { return }
        if locating { return log("a marker is still being located", .warn) }
        if markers.count >= Self.maxMarkers { return log("\(Self.maxMarkers) markers is the limit; clear one first", .warn) }
        do {
            guard let located = try await locateTap(at: stagePoint, stageSize: stageSize) else { return }
            let target = located.target
            let radius = (target.tip[0] * target.tip[0] + target.tip[1] * target.tip[1]).squareRoot()
            markers.append(SequenceMarker(u: located.tapped.u, v: located.tapped.v, pixel: target.pixel,
                                          target: target, radius: radius))
            let point = target.tip.map { String(format: "%.3f", $0) }.joined(separator: ", ")
            let odd = markers.count % 2 == 1
            log("marker \(markers.count) at tip [\(point)] m · \(Int((located.tapHeight * 1000).rounded())) mm up"
                + (odd ? " · gripper will close" : " · gripper will open"), odd ? .warn : .good)
        } catch {
            log("marker not added: \(error)", .bad)
        }
    }

    func addVia(at stagePoint: CGPoint, stageSize: CGSize) async {
        guard cameraOn else { return }
        if calib || busy { return }
        if locating { return log("a marker is still being located", .warn) }
        guard !markers.isEmpty else {
            return log("place a marker first: vias attach to the last marker", .warn)
        }
        let ownerIdx = markers.count - 1
        if markers[ownerIdx].vias.count >= Self.maxVias {
            return log("\(Self.maxVias) vias per marker is the limit", .warn)
        }
        do {
            guard let located = try await locateTap(at: stagePoint, stageSize: stageSize) else { return }
            guard !markers.isEmpty else { return }
            let idx = markers.count - 1
            let via = ViaPoint(u: located.tapped.u, v: located.tapped.v,
                               pixel: located.target.pixel, tip: located.target.tip)
            markers[idx].vias.append(via)
            markers[idx].target.via = markers[idx].vias.map(\.tip)
            let point = located.target.tip.map { String(format: "%.3f", $0) }.joined(separator: ", ")
            log("via \(markers[idx].vias.count) to reach marker \(markers.count) at tip [\(point)] m · \(Int((located.tapHeight * 1000).rounded())) mm up · pass-through", .good)
        } catch {
            log("via not added: \(error)", .bad)
        }
    }

    // MARK: reach overlay

    func toggleReach() {
        reachOn.toggle()
        if reachOn {
            log("reach overlay on: the shaded band is where a marker can be planned", .good)
            Task { await applyReach() }
        } else {
            log("reach overlay off", .warn)
            reachError = ""
        }
    }

    func applyReach() async {
        reachError = ""
        do {
            let config = try await loadConfig()
            await recomputeBand(config: config)
            if reachBand == nil {
                reachError = "the arm model has no reachable band at this height"
                return
            }
            startReanchorLoop()
        } catch {
            reachError = "\(error)"
            log("reach overlay: \(error)", .bad)
        }
    }

    private func recomputeBand(config: ReachConfig) async {
        let planeZ = config.planeZ
        let hoverM = height
        let tipM = config.tipM
        let axis = topDown ? "x+" : "current"
        let key = "\(planeZ)|\(hoverM)|\(tipM)|\(axis)"
        if key == bandKey, reachBand != nil { return }
        bandTask?.cancel()
        let task = Task.detached(priority: .userInitiated) {
            ArmModel.computeReachBand(planeZ: planeZ, hoverM: hoverM, tipM: tipM, toolAxis: axis)
        }
        bandTask = Task {
            let band = await task.value
            if Task.isCancelled { return }
            self.reachBand = band
            self.bandKey = key
            if band == nil { self.reachError = "the arm model has no reachable band at this height" }
            else { self.reachError = "" }
        }
        await bandTask?.value
    }

    /// Recompute the reach band immediately (e.g. after switching gripper mode).
    func recomputeBandNow() {
        heightCoalesce?.cancel()
        heightCoalesce = nil
        guard reachOn, let config else { return }
        Task { await recomputeBand(config: config) }
    }

    /// Coalesce a height drag into one band recompute per ~110 ms, trailing.
    func scheduleBandRecompute() {
        guard reachOn, config != nil else { return }
        if heightCoalesce != nil { return }
        heightCoalesce = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 110_000_000)
            guard let self else { return }
            self.heightCoalesce = nil
            guard self.reachOn, let config = self.config else { return }
            await self.recomputeBand(config: config)
        }
    }

    // MARK: projection (ARKit intrinsics + displayTransform)

    /// Project a base-frame point to image pixels with the live pose.
    func projectImagePixel(_ point: Vec3) -> [Double]? {
        guard let frame = camera.currentFrame, let pose = displayPose else { return nil }
        guard let pixel = CameraGeometry.project(camera.intrinsics(frame), pose: Pose(T: pose), point: point) else { return nil }
        return [pixel.u, pixel.v]
    }

    /// Project a base-frame point to a stage point with the live pose (pins).
    func projectPoint(_ point: Vec3, stageSize: CGSize) -> CGPoint? {
        guard let frame = camera.currentFrame, let pose = displayPose,
              let box = contentBox(stageSize: stageSize) else { return nil }
        guard let pixel = CameraGeometry.project(camera.intrinsics(frame), pose: Pose(T: pose), point: point) else { return nil }
        return imageToStage(u: pixel.u, v: pixel.v, frame: frame, box: box)
    }

    struct ReachRings {
        var nominalOuter: [CGPoint]
        var nominalInner: [CGPoint]
        var extOuter: [CGPoint]
        var extInner: [CGPoint]
        var hasNominal: Bool
        var hasYellowInner: Bool
        var hasYellowOuter: Bool
        var base: CGPoint?
    }

    /// The band's ring points in stage coordinates, for the Canvas overlay.
    func reachRingPoints(stageSize: CGSize) -> ReachRings? {
        guard reachOn, let band = reachBand, let frame = camera.currentFrame,
              let pose = displayPose, let box = contentBox(stageSize: stageSize) else { return nil }
        let intrinsics = camera.intrinsics(frame)
        let poseValue = Pose(T: pose)
        let samples = 128
        func ringPoint(radius: Double, angle: Double) -> CGPoint? {
            let point: Vec3 = [radius * cos(angle), radius * sin(angle), band.tipHeight]
            guard let pixel = CameraGeometry.project(intrinsics, pose: poseValue, point: point) else { return nil }
            return imageToStage(u: pixel.u, v: pixel.v, frame: frame, box: box)
        }
        func sampleRing(radius: Double) -> [CGPoint] {
            var pts: [CGPoint] = []
            pts.reserveCapacity(samples + 1)
            for index in 0...samples {
                let angle = -band.sector + (2 * band.sector * Double(index)) / Double(samples)
                if let pt = ringPoint(radius: radius, angle: angle) { pts.append(pt) }
            }
            return pts
        }
        let base = ringPoint(radius: 0, angle: 0)
        if let nom = band.nominal {
            let hasYellowInner = band.inner < nom.inner - 0.005
            let hasYellowOuter = band.outer > nom.outer + 0.005
            return ReachRings(
                nominalOuter: sampleRing(radius: nom.outer),
                nominalInner: sampleRing(radius: nom.inner),
                extOuter: hasYellowOuter ? sampleRing(radius: band.outer) : [],
                extInner: hasYellowInner ? sampleRing(radius: band.inner) : [],
                hasNominal: true,
                hasYellowInner: hasYellowInner,
                hasYellowOuter: hasYellowOuter,
                base: base)
        } else {
            return ReachRings(
                nominalOuter: [],
                nominalInner: [],
                extOuter: sampleRing(radius: band.outer),
                extInner: sampleRing(radius: band.inner),
                hasNominal: false,
                hasYellowInner: false,
                hasYellowOuter: false,
                base: base)
        }
    }

    var reachLegend: (first: String, second: String, isNominal: Bool)? {
        guard let band = reachBand, let config else { return nil }
        let label: String
        if cameraMode == "fixed" {
            label = "fixed rig (\(cameraKey))"
        } else if let tagID = anchoredTagID {
            let modePart = anchoredTagMode.isEmpty ? "" : " \(anchoredTagMode)"
            label = "ARKit + tag #\(tagID)\(modePart)"
        } else if anchorSource == "depth" {
            label = "ARKit + depth anchor"
        } else {
            label = "ARKit + tag anchor"
        }
        let isTopDown = band.toolAxis == "x+"
        let nom = band.nominal
        let hasYellowInner = nom.map { band.inner < $0.inner - 0.005 } ?? false
        let hasYellowOuter = nom.map { band.outer > $0.outer + 0.005 } ?? false
        let pitchHint: String
        if nom == nil {
            let deg = Int(band.extendedPitchDeg.rounded())
            pitchHint = "pitched \(deg)°"
        } else if hasYellowInner || hasYellowOuter {
            pitchHint = isTopDown ? "90° / yellow 60°" : "0° / yellow ≤30°"
        } else {
            pitchHint = ""
        }
        let first = String(format: "arm reach · %.2f–%.2f m", band.inner, band.outer)
            + (isTopDown ? " · top-down" : "")
        let second = "tip \(Int(((band.tipHeight - config.planeZ) * 1000).rounded())) mm up"
            + (pitchHint.isEmpty ? "" : " · \(pitchHint)")
            + " · " + label
        return (first, second, nom != nil)
    }

    /// The message the empty overlay shows.
    var reachEmptyMessage: String? {
        guard reachOn else { return nil }
        if !cameraOn { return "start the camera first" }
        if config == nil { return reachError.isEmpty ? "reading the calibration…" : reachError }
        if reachBand == nil { return reachError.isEmpty ? "computing the reach band…" : reachError }
        if cameraMode == "fixed" {
            return config?.fixedPose(for: cameraKey) == nil ? "no fixed rig fitted (\(cameraKey)): fit one with Rig" : nil
        }
        if let frame = camera.currentFrame, !camera.trackingIsNormal {
            return "ARKit tracking \(camera.trackingText(frame))"
        }
        if anchor == nil {
            return (config?.configuredMarkers().isEmpty ?? true)
                ? "fit a fixed rig or configure a base tag"
                : "point the camera at a base tag to anchor"
        }
        return displayPose == nil ? "waiting for a fresh ARKit frame" : nil
    }

    /// A marker pin's stage position: live projection first, tap pixel fallback.
    func markerStagePoint(_ marker: SequenceMarker, stageSize: CGSize) -> CGPoint? {
        if let live = projectPoint(marker.target.tip, stageSize: stageSize) {
            return live
        }
        guard let frame = camera.currentFrame, let box = contentBox(stageSize: stageSize) else { return nil }
        return imageToStage(u: marker.pixel[0], v: marker.pixel[1], frame: frame, box: box)
    }

    /// A via pin's stage position: live projection first, tap pixel fallback.
    func viaStagePoint(_ via: ViaPoint, stageSize: CGSize) -> CGPoint? {
        if let live = projectPoint(via.tip, stageSize: stageSize) {
            return live
        }
        guard let frame = camera.currentFrame, let box = contentBox(stageSize: stageSize) else { return nil }
        return imageToStage(u: via.pixel[0], v: via.pixel[1], frame: frame, box: box)
    }
}
