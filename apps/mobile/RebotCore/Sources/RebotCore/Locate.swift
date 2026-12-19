/* Locate a tap in the arm frame, ported from web/locate.js `tipTarget`.
 *
 * The tip is the direct intersection of the tap ray with plane_z + height:
 * its x/y move along the ray as the height changes.
 */
import Foundation

public struct TipTarget: Codable, Equatable {
    public var tip: [Double]
    public var pixel: [Double]
    public var tap: TapPixel
    public var turn: Int
    public var via: [[Double]]?
    public var action: String?
    public var yawDeg: Double?
    public var yawSymmetric: Bool?
    public var closeWidthMm: Double?
    public var camera: String?

    public struct TapPixel: Codable, Equatable {
        public var u: Double
        public var v: Double
        public init(u: Double, v: Double) {
            self.u = u
            self.v = v
        }
    }

    enum CodingKeys: String, CodingKey {
        case tip, pixel, tap, turn, via, action, camera
        case yawDeg = "yaw_deg"
        case yawSymmetric = "yaw_symmetric"
        case closeWidthMm = "close_width_mm"
    }

    public init(tip: [Double], pixel: [Double], tap: TapPixel, turn: Int,
                via: [[Double]]? = nil, action: String? = nil,
                yawDeg: Double? = nil, yawSymmetric: Bool? = nil,
                closeWidthMm: Double? = nil, camera: String? = nil) {
        self.tip = tip
        self.pixel = pixel
        self.tap = tap
        self.turn = turn
        self.via = via
        self.action = action
        self.yawDeg = yawDeg
        self.yawSymmetric = yawSymmetric
        self.closeWidthMm = closeWidthMm
        self.camera = camera
    }
}

public struct TriangulatedTip: Equatable {
    public var tip: [Double]
    public var heightM: Double
    public var skewM: Double
    public var skewMm: Double
    public var angleDeg: Double
    public var depth1M: Double
    public var depth2M: Double
    public var pixel1: [Double]
    public var pixel2: [Double]
}

public struct SolveTagResult {
    public var TBaseCam: Mat4
    public var id: Int
    public var mode: String
    public var rms: Double
}

public enum Locate {
    private static func prepareCameraAndPixel(
        calibration: Calibration, u: Double, v: Double,
        videoWidth: Int, videoHeight: Int, turn: Int?
    ) throws -> (at: (Double, Double), camera: CameraIntrinsics, applied: Int) {
        let width = videoWidth > 0 ? videoWidth : calibration.imageSize[0]
        let heightPx = videoHeight > 0 ? videoHeight : calibration.imageSize[1]

        let applied: Int
        if let turn {
            applied = ((turn % 4) + 4) % 4
        } else {
            let guessed = CameraGeometry.shapeTurn(calibrationSize: calibration.imageSize,
                                                   frameSize: [width, heightPx])
            guard guessed >= 0 else {
                throw GeometryError.message("the stream turn is unknown and the frame shape does not determine it")
            }
            applied = guessed
        }
        let at: (Double, Double)
        let camera: CameraIntrinsics
        if applied != 0 {
            let rotated = CameraGeometry.mapPixel(u: u, v: v, size: [width, heightPx], turns: applied)
            let uprightW = Double(applied % 2 != 0 ? heightPx : width)
            let uprightH = Double(applied % 2 != 0 ? width : heightPx)
            at = (rotated.0 * Double(calibration.imageSize[0]) / uprightW,
                  rotated.1 * Double(calibration.imageSize[1]) / uprightH)
            camera = try CameraGeometry.makeCamera(calibration,
                                                   videoWidth: calibration.imageSize[0],
                                                   videoHeight: calibration.imageSize[1])
        } else {
            at = (u, v)
            camera = try CameraGeometry.makeCamera(calibration, videoWidth: width, videoHeight: heightPx)
        }
        return (at, camera, applied)
    }

    public static func tipTarget(calibration: Calibration, T: Mat4, u: Double, v: Double,
                                 planeZ: Double, tapHeight: Double,
                                 videoWidth: Int, videoHeight: Int, turn: Int?) throws -> TipTarget {
        guard tapHeight.isFinite else { throw GeometryError.message("the tap height is not a number") }
        let prep = try prepareCameraAndPixel(calibration: calibration, u: u, v: v,
                                             videoWidth: videoWidth, videoHeight: videoHeight, turn: turn)
        let tip = try CameraGeometry.rayPlane(camera: prep.camera, T: T, u: prep.at.0, v: prep.at.1,
                                              planeZ: planeZ + tapHeight).point
        return TipTarget(tip: tip, pixel: [u, v], tap: .init(u: u, v: v), turn: prep.applied)
    }

    public static func triangulateTips(
        cal1: Calibration, T1: Mat4, u1: Double, v1: Double, w1: Int, h1: Int, turn1: Int?,
        cal2: Calibration, T2: Mat4, u2: Double, v2: Double, w2: Int, h2: Int, turn2: Int?,
        planeZ: Double
    ) throws -> TriangulatedTip {
        let p1 = try prepareCameraAndPixel(calibration: cal1, u: u1, v: v1,
                                           videoWidth: w1, videoHeight: h1, turn: turn1)
        let p2 = try prepareCameraAndPixel(calibration: cal2, u: u2, v: v2,
                                           videoWidth: w2, videoHeight: h2, turn: turn2)
        let res = try CameraGeometry.triangulateRays(
            cam1: p1.camera, T1: T1, u1: p1.at.0, v1: p1.at.1,
            cam2: p2.camera, T2: T2, u2: p2.at.0, v2: p2.at.1)
        let pz = planeZ.isFinite ? planeZ : 0.0
        return TriangulatedTip(
            tip: res.point,
            heightM: res.point[2] - pz,
            skewM: res.skewM,
            skewMm: res.skewMm,
            angleDeg: res.angleDeg,
            depth1M: res.depth1M,
            depth2M: res.depth2M,
            pixel1: [u1, v1],
            pixel2: [u2, v2])
    }

    /// Reverses marker targets for Undo replay, matching web/markers.js `reverseTargets`.
    /// Marker `k+1`'s incoming vias become marker `k`'s incoming vias in reverse order.
    public static func reverseTargets(_ targets: [TipTarget]) -> [TipTarget] {
        guard !targets.isEmpty else { return [] }
        let n = targets.count
        var out: [TipTarget] = []
        out.reserveCapacity(n)
        for i in 0..<n {
            let origIdx = n - 1 - i
            var copy = targets[origIdx]
            copy.via = nil
            if i > 0 {
                let prevOrig = targets[origIdx + 1]
                if let prevVias = prevOrig.via, !prevVias.isEmpty {
                    copy.via = Array(prevVias.reversed())
                }
            }
            out.append(copy)
        }
        return out
    }

    /// `solveTagDetailed`: find any configured base tag in the tapped frame and solve T_base_cam.
    public static func solveTagDetailed(gray: GrayImage, calibration: Calibration,
                                        markers: [MarkerConfig], planeZ: Double) throws -> SolveTagResult {
        let supported = ArucoEye.supportedMarkers(markers)
        guard !supported.isEmpty else {
            throw GeometryError.message("no base tag is configured")
        }
        let allowedIds = supported.map { $0.id ?? 0 }
        guard let found = ArucoDetector.detectFrame(gray, allowedIds: allowedIds) else {
            throw GeometryError.message("the base tag is not in the tapped frame")
        }
        let matched = supported.first { ($0.id ?? 0) == found.id } ?? supported[0]
        let scaled = try CameraGeometry.scaleCalibration(calibration, width: gray.width, height: gray.height)
        guard let pose = ArucoPose.poseFromCorners(corners: found.corners, calibration: scaled,
                                                   marker: matched, planeZ: planeZ) else {
            throw GeometryError.message("the base tag pose could not be solved")
        }
        return SolveTagResult(TBaseCam: pose.TBaseCam, id: found.id,
                              mode: matched.effectiveMode, rms: pose.rms)
    }

    /// `solveTag`: find any configured tag in the tapped frame and solve T_base_cam.
    public static func solveTag(gray: GrayImage, calibration: Calibration,
                                markers: [MarkerConfig], planeZ: Double) throws -> Mat4 {
        try solveTagDetailed(gray: gray, calibration: calibration, markers: markers, planeZ: planeZ).TBaseCam
    }

    /// `solveTag`: single-marker convenience overload.
    public static func solveTag(gray: GrayImage, calibration: Calibration,
                                marker: MarkerConfig, planeZ: Double) throws -> Mat4 {
        try solveTag(gray: gray, calibration: calibration, markers: [marker], planeZ: planeZ)
    }
}
