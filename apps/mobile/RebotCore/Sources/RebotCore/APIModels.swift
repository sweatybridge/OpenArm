/* Wire models for the capture server routes the phone page uses.
 * Only the fields the client reads are declared; the rest is ignored.
 */
import Foundation

public struct StreamTurn: Codable, Equatable {
    public var turns: Int?
    public var source: String?
}

public struct RigInfo: Codable, Equatable {
    public var fingerprint: String?
}

/// Per-camera slot payload under `/reach.json`'s `cameras` object (`cam1`, `cam2`).
public struct CameraReachConfig: Codable {
    public var mode: String?
    public var whip: String?
    public var whep: String?
    public var calibration: Calibration?
    public var streamTurn: StreamTurn?
    public var TBaseCam: Mat4?
    public var rig: RigInfo?

    enum CodingKeys: String, CodingKey {
        case mode, whip, whep, calibration, rig
        case streamTurn = "stream_turn"
        case TBaseCam = "T_base_cam"
    }
}

/// GET /reach.json
public struct ReachConfig: Codable {
    public var ok: Bool?
    public var camera: String?
    public var mode: String?
    public var toolAxis: String?
    public var planeZ: Double
    public var hoverM: Double
    public var verticalHoverM: Double?
    public var minZ: Double?
    public var verticalMinZ: Double?
    public var tipM: Double
    public var marker: MarkerConfig?
    public var markers: [MarkerConfig]?
    public var calibration: Calibration
    public var streamTurn: StreamTurn?
    public var TBaseCam: Mat4?
    public var rig: RigInfo?
    public var cameras: [String: CameraReachConfig]?

    enum CodingKeys: String, CodingKey {
        case ok, camera, mode
        case toolAxis = "tool_axis"
        case planeZ = "plane_z"
        case hoverM = "hover_m"
        case verticalHoverM = "vertical_hover_m"
        case minZ = "min_z"
        case verticalMinZ = "vertical_min_z"
        case tipM = "tip_m"
        case marker, markers, calibration
        case streamTurn = "stream_turn"
        case TBaseCam = "T_base_cam"
        case rig, cameras
    }

    public func cameraSlot(_ cameraKey: String) -> CameraReachConfig? {
        cameras?[cameraKey]
    }

    public func fixedPose(for cameraKey: String) -> Mat4? {
        if let pose = cameras?[cameraKey]?.TBaseCam { return pose }
        return cameraKey == "cam1" ? TBaseCam : nil
    }

    public func calibration(for cameraKey: String) -> Calibration {
        cameras?[cameraKey]?.calibration ?? calibration
    }

    public func streamTurn(for cameraKey: String) -> StreamTurn? {
        cameras?[cameraKey]?.streamTurn ?? (cameraKey == "cam1" ? streamTurn : nil)
    }

    /// Configured base markers: prefers multi-tag `markers`, falling back to legacy `marker`.
    public func configuredMarkers() -> [MarkerConfig] {
        if let markers, !markers.isEmpty {
            return markers.filter { $0.at.count == 3 }
        }
        if let marker, marker.at.count == 3 {
            return [marker]
        }
        return []
    }
}

/// Per-camera slot status under `/health`'s `cameras` object (`cam1`, `cam2`).
public struct CameraHealth: Codable, Equatable {
    public var mode: String?
    public var whip: String?
    public var whep: String?
    public var rig: Bool?
}

/// GET /health (the fields phone.html reads).
public struct Health: Codable {
    public var ok: Bool?
    public var latest: String?
    public var whip: String?
    public var whip2: String?
    public var mode: String?
    public var rig: RigInfo?
    public var rig2: RigInfo?
    public var cameras: [String: CameraHealth]?
    public var markers: [MarkerConfig]?
    public var markersCount: Int?
    public var planeZ: Double?
    public var hoverM: Double?
    public var verticalHoverM: Double?
    public var minZ: Double?
    public var verticalMinZ: Double?
    public var execute: Bool?
    public var streamTurn: StreamTurn?

    enum CodingKeys: String, CodingKey {
        case ok, latest, whip, whip2, mode, rig, rig2, cameras, markers, execute
        case markersCount = "markers_count"
        case planeZ = "plane_z"
        case hoverM = "hover_m"
        case verticalHoverM = "vertical_hover_m"
        case minZ = "min_z"
        case verticalMinZ = "vertical_min_z"
        case streamTurn = "stream_turn"
    }

    public func effectiveMode(for cameraKey: String) -> String? {
        cameras?[cameraKey]?.mode ?? mode
    }

    public func rigInfo(for cameraKey: String) -> RigInfo? {
        cameraKey == "cam2" ? rig2 : rig
    }

    public func whipDisabled(for cameraKey: String) -> Bool {
        if let slotWhip = cameras?[cameraKey]?.whip {
            return slotWhip.isEmpty
        }
        if cameraKey == "cam2", let whip2 {
            return whip2.isEmpty
        }
        return whip == ""
    }
}

/// Options sent with POST /sequence.
public struct SequenceOptions: Codable, Equatable {
    public var toolAxis: String
    public var entry: String

    enum CodingKeys: String, CodingKey {
        case toolAxis = "tool_axis"
        case entry
    }

    public init(toolAxis: String, entry: String) {
        self.toolAxis = toolAxis
        self.entry = entry
    }
}

/// Request body for POST /sequence.
public struct SequenceRequest: Codable, Equatable {
    public var targets: [TipTarget]
    public var options: SequenceOptions

    public init(targets: [TipTarget], options: SequenceOptions) {
        self.targets = targets
        self.options = options
    }
}

/// Structured planner refusal advice for preview-only auto-snap.
public struct SequenceAdvice: Codable, Equatable {
    public var kind: String?
    public var marker: Int?
    public var tip: [Double]?
    public var distanceMm: Double?
    public var toolAxis: String?
    public var yawDeg: Double?

    enum CodingKeys: String, CodingKey {
        case kind, marker, tip
        case distanceMm = "distance_mm"
        case toolAxis = "tool_axis"
        case yawDeg = "yaw_deg"
    }

    public init(kind: String? = nil, marker: Int? = nil, tip: [Double]? = nil,
                distanceMm: Double? = nil, toolAxis: String? = nil, yawDeg: Double? = nil) {
        self.kind = kind
        self.marker = marker
        self.tip = tip
        self.distanceMm = distanceMm
        self.toolAxis = toolAxis
        self.yawDeg = yawDeg
    }
}

/// POST /sequence response.
public struct SequenceResponse: Codable {
    public struct Plan: Codable {
        public struct Summary: Codable {
            public var markers: Int?
            public var waypoints: Int?
            public var durationS: Double?
            enum CodingKeys: String, CodingKey {
                case markers, waypoints
                case durationS = "duration_s"
            }
        }
        public var id: String?
        public var summary: Summary?
        public var execute: Bool?
    }
    public var ok: Bool?
    public var plan: Plan?
    public var execute: Bool?
    public var error: String?
    public var stage: String?
    public var advice: SequenceAdvice?
}

/// POST /execute response.
public struct ExecuteResponse: Codable {
    public var ok: Bool?
    public var error: String?
}

/// POST /capture response.
public struct CaptureResponse: Codable {
    public var ok: Bool?
    public var id: String?
    public var error: String?
}

/// A generic error body ({ok:false, error:"..."} or plain text).
public struct ServerError: Codable {
    public var ok: Bool?
    public var error: String?
}

/// GET /pose (proxied to the arm gateway): the rebot-edge pose dump.
public struct PoseResponse: Codable {
    public struct Pose: Codable {
        public var q: [Double]?
    }
    public var ok: Bool?
    public var pose: Pose?
    public var error: String?
}
