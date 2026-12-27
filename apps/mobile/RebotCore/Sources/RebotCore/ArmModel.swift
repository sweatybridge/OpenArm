/* Arm kinematics and the reach band, ported 1:1 from web/b601-model.js
 * (which is itself transcribed from apps/host/lib/b601_ik.py / the Seeed URDF).
 */
import Foundation

public struct ReachBand: Equatable {
    public struct Range: Equatable {
        public var inner: Double
        public var outer: Double
        public init(inner: Double, outer: Double) {
            self.inner = inner
            self.outer = outer
        }
    }

    public var inner: Double
    public var outer: Double
    public var nominal: Range?
    public var nominalPitchDeg: Double
    public var extendedPitchDeg: Double
    public var sector: Double
    public var tipHeight: Double
    public var flangeZ: Double
    public var toolAxis: String

    public init(inner: Double, outer: Double, nominal: Range? = nil,
                nominalPitchDeg: Double = 0, extendedPitchDeg: Double = 30,
                sector: Double, tipHeight: Double, flangeZ: Double,
                toolAxis: String = "current") {
        self.inner = inner
        self.outer = outer
        self.nominal = nominal
        self.nominalPitchDeg = nominalPitchDeg
        self.extendedPitchDeg = extendedPitchDeg
        self.sector = sector
        self.tipHeight = tipHeight
        self.flangeZ = flangeZ
        self.toolAxis = toolAxis
    }
}

public enum ArmModel {
    struct Joint {
        var xyz: Vec3
        var rpy: Vec3
        var axis: Vec3
        var lo: Double
        var hi: Double
    }

    static let chain: [Joint] = [
        Joint(xyz: [-0.00034283, -0.00098683, 0.075], rpy: [0, 0, 0], axis: [0, 0, -1], lo: -2.80, hi: 2.80),
        Joint(xyz: [0.020343, 0.027237, 0.07], rpy: [-1.5708, 0, 0], axis: [0, 0, 1], lo: 0, hi: 3.14),
        Joint(xyz: [-0.236, 0, 0], rpy: [0, 0, 0], axis: [0, 0, -1], lo: 0, hi: 3.14),
        Joint(xyz: [0.228, -0.072746, 0.0045], rpy: [0, 0, 0], axis: [0, 0, -1], lo: -1.57, hi: 1.57),
        Joint(xyz: [0.087, -0.048, -0.03075], rpy: [-1.5708, 0, 0], axis: [0, 0, -1], lo: -1.57, hi: 1.57),
        Joint(xyz: [0.0365, 0, 0.048], rpy: [0, 1.5708, 0], axis: [0, 0, -1], lo: -3.14, hi: 3.14),
    ]
    static let toolXYZ: Vec3 = [0, 0, 0.16621]
    static let toolRPY: Vec3 = [3.1416, -1.5708, 0]
    static let limits: [(Double, Double)] = chain.map { ($0.lo, $0.hi) }

    /// The planner's --max-reach gate.
    public static let maxReach = 0.75

    static let seeds: [[Double]] = [
        [0, 2.02, 0.52, 1.5, 0, 0],
        [0, 2.457, 1.246, 1.315, -0.376, 0.034],
        [0, 1.2, 0.2, 1.5, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ]

    /// Top-down / pitched orientations: Ry(pitchDeg), where 0 deg is flat horizontal
    /// (`tool_axis = "current"`) and 90 deg is straight down (`tool_axis = "x+"`).
    static func rotY(_ deg: Double) -> Mat3 {
        let rad = deg * .pi / 180
        let c = cos(rad), s = sin(rad)
        return [
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c],
        ]
    }

    static let pitchedSeeds: [[Double]] = [
        [0, 2.02, 0.52, 1.5, 0, 0],
        [0, 2.457, 1.246, 1.315, -0.376, 0.034],
        [0, 1.6, 0.6, 0.8, 0, 0],
        [0, 1.8, 1.4, -0.4, 0, 0],
        [0, 1.5, 1.5, -1.5, 0, 0],
        [0, 1.1, 1.1, -1.5, 0, 0],
        [0, 2.0, 2.0, -1.5, 0, 0],
        [0, 0.8, 0.8, -1.5, 0, 0],
        [0, 0, 0.14, 0, 0, 0],
    ]

    static let verticalApproach = 0.06
    static let horizontalExtPitchDeg = 30.0
    static let topDownExtPitchDeg = 60.0

    public struct FKResult {
        public var rotation: Mat3
        public var position: Vec3
        public var frames: [(position: Vec3, axis: Vec3)]
    }

    public static func forward(_ q: [Double], withFrames: Bool = false) -> FKResult {
        var rotation = M3.identity()
        var position: Vec3 = [0, 0, 0]
        var frames: [(position: Vec3, axis: Vec3)] = []
        for index in 0..<chain.count {
            let joint = chain[index]
            position = V3.add(position, M3.vec(rotation, joint.xyz))
            rotation = M3.mul(rotation, M3.rpyToMatrix(joint.rpy))
            if withFrames {
                frames.append((position: position, axis: M3.vec(rotation, joint.axis)))
            }
            rotation = M3.mul(rotation, M3.axisAngle(joint.axis, q[index]))
        }
        position = V3.add(position, M3.vec(rotation, toolXYZ))
        rotation = M3.mul(rotation, M3.rpyToMatrix(toolRPY))
        return FKResult(rotation: rotation, position: position, frames: frames)
    }

    static func withinLimits(_ q: [Double], margin: Double = 0) -> Bool {
        for index in 0..<limits.count {
            if q[index] < limits[index].0 + margin || q[index] > limits[index].1 - margin { return false }
        }
        return true
    }

    public struct IKInfo {
        public var ok: Bool
        public var posErr: Double
        public var rotErr: Double
    }

    /// The same damped least squares as `b601_ik.ik()`.
    public static func inverseKinematics(targetPosition: Vec3, targetRotation: Mat3,
                                         seed: [Double]) -> (q: [Double], info: IKInfo) {
        let tolPosition = 1e-3
        let tolRotation = 2e-3
        let damping = 0.02
        let rotWeight = 0.5
        let maxStep = 0.15
        let low = limits.enumerated().map { min($0.element.0, seed[$0.offset]) }
        let high = limits.enumerated().map { max($0.element.1, seed[$0.offset]) }
        var q = seed
        var last = IKInfo(ok: false, posErr: 1, rotErr: 1)

        for _ in 0..<160 {
            let current = forward(q, withFrames: true)
            let posErr = V3.sub(targetPosition, current.position)
            let rotErr = M3.rotationError(current: current.rotation, target: targetRotation)
            let positionNorm = V3.norm(posErr)
            let rotationNorm = V3.norm(rotErr)
            last = IKInfo(ok: false, posErr: positionNorm, rotErr: rotationNorm)
            if positionNorm < tolPosition && rotationNorm < tolRotation {
                last.ok = true
                return (q, last)
            }

            // Geometric Jacobian, rows 0-2 linear and 3-5 angular.
            var jacobian = [[Double]](repeating: [Double](repeating: 0, count: 6), count: 6)
            for joint in 0..<6 {
                let frame = current.frames[joint]
                let d = V3.sub(current.position, frame.position)
                let linear = V3.cross(frame.axis, d)
                jacobian[0][joint] = linear[0]
                jacobian[1][joint] = linear[1]
                jacobian[2][joint] = linear[2]
                jacobian[3][joint] = frame.axis[0]
                jacobian[4][joint] = frame.axis[1]
                jacobian[5][joint] = frame.axis[2]
            }
            for row in 3..<6 {
                for joint in 0..<6 { jacobian[row][joint] *= rotWeight }
            }

            var system = [[Double]](repeating: [Double](repeating: 0, count: 6), count: 6)
            for row in 0..<6 {
                for column in 0..<6 {
                    var value = 0.0
                    for k in 0..<6 { value += jacobian[row][k] * jacobian[column][k] }
                    system[row][column] = value + (row == column ? damping * damping : 0)
                }
            }
            let errorVector = posErr + rotErr.map { $0 * rotWeight }
            guard let solved = solveLinear(system, errorVector) else { return (q, last) }

            var step = [Double](repeating: 0, count: 6)
            for joint in 0..<6 {
                for row in 0..<6 { step[joint] += jacobian[row][joint] * solved[row] }
            }
            let largest = step.map { abs($0) }.max() ?? 0
            if largest > maxStep {
                for joint in 0..<6 { step[joint] *= maxStep / largest }
            }

            let previous = positionNorm + rotWeight * rotationNorm
            for attempt in 0..<6 {
                let candidate = q.enumerated().map { index, value in
                    max(low[index], min(high[index], value + step[index]))
                }
                let trial = forward(candidate)
                let trialPosition = V3.norm(V3.sub(targetPosition, trial.position))
                let trialRotation = M3.rotationError(current: trial.rotation, target: targetRotation)
                let trialError = trialPosition + rotWeight * V3.norm(trialRotation)
                if trialError < previous || attempt == 5 {
                    q = candidate
                    break
                }
                for joint in 0..<6 { step[joint] *= 0.5 }
            }
        }
        return (q, last)
    }

    static func solveAt(radius: Double, flangeZ: Double, seed: [Double], targetRotation: Mat3) -> [Double]? {
        let target: Vec3 = [radius, 0, flangeZ]
        let attempt = inverseKinematics(targetPosition: target, targetRotation: targetRotation, seed: seed)
        if !attempt.info.ok || !withinLimits(attempt.q) { return nil }
        let actual = forward(attempt.q)
        let dx = actual.position[0] - radius
        let dy = actual.position[1]
        let dz = actual.position[2] - flangeZ
        if (dx * dx + dy * dy + dz * dz).squareRoot() > 0.003 { return nil }
        return attempt.q
    }

    /// One radial scan at +x describes every angle. `pitchDeg` is the tool pitch:
    /// 0 is flat horizontal (`tool_axis = "current"`), 90 is straight down
    /// (`tool_axis = "x+"`). `requireVerticalStage` is only set for top-down
    /// orientations, which use a vertical descend from `verticalApproach` above.
    static func scanPitchBand(flangeZ: Double, pitchDeg: Double, requireVerticalStage: Bool) -> (inner: Double, outer: Double)? {
        let step = 0.01
        let targetRot = abs(pitchDeg) < 1e-9 ? M3.identity() : rotY(pitchDeg)
        let seeds = abs(pitchDeg) < 1e-9 ? ArmModel.seeds : pitchedSeeds

        func solveOne(_ radius: Double, _ z: Double, _ seed: [Double]) -> [Double]? {
            if let q = solveAt(radius: radius, flangeZ: z, seed: seed, targetRotation: targetRot) { return q }
            for candidate in seeds {
                if let q = solveAt(radius: radius, flangeZ: z, seed: candidate, targetRotation: targetRot) { return q }
            }
            return nil
        }

        func reachable(_ radius: Double, _ seed: [Double]) -> [Double]? {
            guard let q = solveOne(radius, flangeZ, seed) else { return nil }
            if requireVerticalStage {
                guard solveOne(radius, flangeZ + verticalApproach, q) != nil else { return nil }
            }
            return q
        }

        var anchor: Double?
        var seed = seeds[0]
        let anchors = pitchDeg >= 45
            ? [0.25, 0.30, 0.20, 0.35, 0.40, 0.15, 0.45, 0.12, 0.50]
            : [0.60, 0.50, 0.40, 0.65, 0.30, 0.70, 0.45, 0.20]
        for candidate in anchors {
            if anchor != nil { break }
            if let q = reachable(candidate, seed) {
                anchor = candidate
                seed = q
            }
        }
        guard let anchor else { return nil }

        var outer = anchor
        var outerSeed = seed
        var radius = anchor + step
        while radius <= 0.90 {
            guard let q = reachable(radius, outerSeed) else { break }
            outer = radius
            outerSeed = q
            radius += step
        }

        var inner = anchor
        var innerSeed = seed
        radius = anchor - step
        while radius >= 0.02 {
            guard let q = reachable(radius, innerSeed) else { break }
            inner = radius
            innerSeed = q
            radius -= step
        }
        return (max(0, inner), min(outer, maxReach))
    }

    /// The arm is rotationally symmetric about base z once the wrist yaw follows
    /// the direction it reaches in, so one radial scan at +x describes every
    /// angle. What is *not* symmetric is joint 1's limits: +-2.8 rad leaves a
    /// 40 deg wedge behind the base that no tool-down pose can enter.
    ///
    /// `flangeZ` is where the *flange* has to be: plane_z + hover_m + tip_m.
    /// The band is the union of the nominal (flat) and the extended (30 deg)
    /// pitch scans; an intermediate pitch is checked if the two don't touch.
    public static func computeReachBand(planeZ: Double, hoverM: Double, tipM: Double,
                                        toolAxis: String? = nil) -> ReachBand? {
        let flangeZ = planeZ + hoverM + tipM
        let topDown = toolAxis == "x+" || toolAxis == "top-down"
        let nominalPitch = topDown ? 90.0 : 0.0
        let extPitch = topDown ? topDownExtPitchDeg : horizontalExtPitchDeg

        let nominal = scanPitchBand(flangeZ: flangeZ, pitchDeg: nominalPitch, requireVerticalStage: topDown)
        let extended = scanPitchBand(flangeZ: flangeZ, pitchDeg: extPitch, requireVerticalStage: topDown)
        if nominal == nil && extended == nil { return nil }

        var inner = Double.infinity
        var outer = -Double.infinity
        if let nominal {
            inner = min(inner, nominal.inner)
            outer = max(outer, nominal.outer)
        }
        if let extended {
            inner = min(inner, extended.inner)
            outer = max(outer, extended.outer)
        }
        // Check an intermediate pitch when nominal & extended don't touch, just in case.
        if let nominal, let extended, (extended.outer < nominal.inner - 0.01 || nominal.outer < extended.inner - 0.01) {
            if let mid = scanPitchBand(flangeZ: flangeZ, pitchDeg: (nominalPitch + extPitch) / 2, requireVerticalStage: topDown) {
                inner = min(inner, mid.inner)
                outer = max(outer, mid.outer)
            }
        }

        return ReachBand(
            inner: max(0, inner),
            outer: min(outer, maxReach),
            nominal: nominal.map { ReachBand.Range(inner: $0.inner, outer: $0.outer) },
            nominalPitchDeg: nominalPitch,
            extendedPitchDeg: extPitch,
            sector: min(abs(limits[0].0), abs(limits[0].1)),
            tipHeight: planeZ + hoverM,
            flangeZ: flangeZ,
            toolAxis: topDown ? "x+" : "current")
    }
}
