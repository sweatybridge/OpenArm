/* Cross-validation of the Swift port against fixtures produced by the REAL
 * web JS modules (see tools/gen_fixtures.js in the repo root of this deliverable).
 */
import XCTest
import RebotCore

/// Anchor for Bundle(for:) when the tests run as an Xcode test bundle (iOS CI)
/// instead of a SwiftPM test target.
final class FixtureBundleToken {}

func fixtureURL(_ name: String) -> URL {
    #if SWIFT_PACKAGE
    return Bundle.module.url(forResource: "Fixtures/\(name)", withExtension: nil)!
    #else
    return Bundle(for: FixtureBundleToken.self).url(forResource: name, withExtension: nil, subdirectory: "Fixtures")!
    #endif
}

func fixtureJSON(_ name: String) -> [String: Any] {
    let data = try! Data(contentsOf: fixtureURL(name + ".json"))
    return try! JSONSerialization.jsonObject(with: data) as! [String: Any]
}

func doubles(_ any: Any) -> [Double] { (any as! [Any]).map { ($0 as! NSNumber).doubleValue } }
func matrix(_ any: Any) -> [[Double]] { (any as! [Any]).map { doubles($0) } }
func pairs(_ any: Any) -> [(Double, Double)] {
    (any as! [Any]).map { let d = doubles($0); return (d[0], d[1]) }
}

func calibrationFrom(_ any: Any) -> Calibration {
    let dict = any as! [String: Any]
    return Calibration(K: matrix(dict["K"]!), dist: doubles(dict["dist"]!),
                       imageSize: (dict["image_size"] as! [Any]).map { ($0 as! NSNumber).intValue })
}

func markerFrom(_ any: Any) -> MarkerConfig {
    let dict = any as! [String: Any]
    return MarkerConfig(sizeM: (dict["size_m"] as! NSNumber).doubleValue,
                        at: doubles(dict["at"]!),
                        yawDeg: (dict["yaw_deg"] as? NSNumber)?.doubleValue,
                        id: (dict["id"] as? NSNumber)?.intValue,
                        dictionary: dict["dictionary"] as? String,
                        mode: dict["mode"] as? String)
}

func assertClose(_ a: Double, _ b: Double, _ tol: Double, _ label: String,
                 file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertLessThanOrEqual(abs(a - b), tol, "\(label): \(a) vs \(b)", file: file, line: line)
}

func assertMatrixClose(_ a: [[Double]], _ b: [[Double]], _ tol: Double, _ label: String,
                       file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertEqual(a.count, b.count, label, file: file, line: line)
    for i in 0..<min(a.count, b.count) {
        for j in 0..<a[i].count {
            assertClose(a[i][j], b[i][j], tol, "\(label)[\(i)][\(j)]", file: file, line: line)
        }
    }
}

final class GeometryTests: XCTestCase {
    func testProjectUndistortRayPlane() throws {
        let fixture = fixtureJSON("geometry")
        let calibration = calibrationFrom(fixture["calibration"]!)
        let T = matrix(fixture["pose"]!)
        let camera = try CameraGeometry.makeCamera(calibration, videoWidth: 810, videoHeight: 1440)
        let pose = Pose(T: T)

        for case_ in fixture["project"] as! [Any] {
            let dict = case_ as! [String: Any]
            let point = doubles(dict["point"]!)
            let pixel = CameraGeometry.project(camera, pose: pose, point: point)
            if dict["pixel"] is NSNull {
                XCTAssertNil(pixel)
            } else {
                let expected = dict["pixel"] as! [String: Any]
                XCTAssertNotNil(pixel)
                let eu = (expected["u"] as! NSNumber).doubleValue
                let ev = (expected["v"] as! NSNumber).doubleValue
                assertClose(pixel!.u, eu, 1e-9 * max(1, abs(eu)), "project.u")
                assertClose(pixel!.v, ev, 1e-9 * max(1, abs(ev)), "project.v")
            }
        }

        for case_ in fixture["undistort"] as! [Any] {
            let dict = case_ as! [String: Any]
            let uv = doubles(dict["uv"]!)
            let expected = doubles(dict["xy"]!)
            let got = CameraGeometry.undistort(u: uv[0], v: uv[1], camera: camera)
            assertClose(got.0, expected[0], 1e-12, "undistort.x")
            assertClose(got.1, expected[1], 1e-12, "undistort.y")
        }

        for case_ in fixture["rayPlane"] as! [Any] {
            let dict = case_ as! [String: Any]
            let uv = doubles(dict["uv"]!)
            let planeZ = (dict["planeZ"] as! NSNumber).doubleValue
            if let error = dict["error"] as? String {
                XCTAssertThrowsError(try CameraGeometry.rayPlane(camera: camera, T: T, u: uv[0], v: uv[1], planeZ: planeZ)) {
                    XCTAssertEqual("\($0)", error)
                }
            } else {
                let hit = try CameraGeometry.rayPlane(camera: camera, T: T, u: uv[0], v: uv[1], planeZ: planeZ)
                let expected = dict["hit"] as! [String: Any]
                let point = doubles(expected["point"]!)
                for i in 0..<3 { assertClose(hit.point[i], point[i], 1e-9, "rayPlane.point") }
                assertClose(hit.distance, (expected["distance"] as! NSNumber).doubleValue, 1e-9, "rayPlane.distance")
                assertClose(hit.grazing, (expected["grazing"] as! NSNumber).doubleValue, 1e-9, "rayPlane.grazing")
            }
        }
    }

    func testMapPixelShapeTurnBlend() {
        let fixture = fixtureJSON("geometry")
        for case_ in fixture["mapPixel"] as! [Any] {
            let dict = case_ as! [String: Any]
            let uv = doubles(dict["uv"]!)
            let size = (dict["size"] as! [Any]).map { ($0 as! NSNumber).intValue }
            let turns = (dict["turns"] as! NSNumber).intValue
            let expected = doubles(dict["at"]!)
            let got = CameraGeometry.mapPixel(u: uv[0], v: uv[1], size: size, turns: turns)
            assertClose(got.0, expected[0], 1e-9, "mapPixel.x")
            assertClose(got.1, expected[1], 1e-9, "mapPixel.y")
        }
        for case_ in fixture["shapeTurn"] as! [Any] {
            let dict = case_ as! [String: Any]
            let c = (dict["calibration"] as! [Any]).map { ($0 as! NSNumber).intValue }
            let f = (dict["frame"] as! [Any]).map { ($0 as! NSNumber).intValue }
            XCTAssertEqual(CameraGeometry.shapeTurn(calibrationSize: c, frameSize: f),
                           (dict["turns"] as! NSNumber).intValue)
        }
        for case_ in fixture["blend"] as! [Any] {
            let dict = case_ as! [String: Any]
            let blended = M3.blendOrientation(current: matrix(dict["current"]!),
                                              target: matrix(dict["target"]!),
                                              fraction: (dict["fraction"] as! NSNumber).doubleValue)
            assertMatrixClose(blended, matrix(dict["blended"]!), 1e-9, "blend")
        }
    }

    func testScaleCalibration() throws {
        let fixture = fixtureJSON("geometry")
        let calibration = calibrationFrom(fixture["calibration"]!)
        let scaled = try CameraGeometry.scaleCalibration(calibration, width: 405, height: 720)
        XCTAssertEqual(scaled.imageSize, [405, 720])
        assertClose(scaled.K[0][0], 500, 1e-12, "fx scaled")
        XCTAssertThrowsError(try CameraGeometry.scaleCalibration(calibration, width: 1440, height: 810))
    }

    func testRodriguesAgainstJS() {
        let fixture = fixtureJSON("geometry")
        for case_ in fixture["rodrigues"] as! [Any] {
            let dict = case_ as! [String: Any]
            let vec = doubles(dict["vec"]!)
            let R = M3.rodrigues(vec)
            assertMatrixClose(R, matrix(dict["R"]!), 1e-9, "rodrigues R")
            let back = M3.rotationToVector(R)
            let expectedBack = doubles(dict["back"]!)
            for i in 0..<3 { assertClose(back[i], expectedBack[i], 1e-9, "rotationToVector") }
            assertMatrixClose(M3.rodrigues(back), matrix(dict["R2"]!), 1e-9, "rodrigues R2")
        }
    }

    func testRayBaseAndTriangulation() throws {
        let fixture = fixtureJSON("geometry")
        let calibration = calibrationFrom(fixture["calibration"]!)
        let tri = fixture["triangulate"] as! [String: Any]
        let T1 = matrix(tri["pose1"]!)
        let T2 = matrix(tri["pose2"]!)
        let px1 = doubles(tri["px1"]!)
        let px2 = doubles(tri["px2"]!)
        let cam = try CameraGeometry.makeCamera(calibration, videoWidth: 810, videoHeight: 1440)

        let ray1 = try CameraGeometry.rayBase(camera: cam, T: T1, u: px1[0], v: px1[1])
        let expRay1 = tri["ray1"] as! [String: Any]
        let expOrigin = doubles(expRay1["origin"]!)
        let expDir = doubles(expRay1["direction"]!)
        for i in 0..<3 {
            assertClose(ray1.origin[i], expOrigin[i], 1e-12, "ray1.origin")
            assertClose(ray1.direction[i], expDir[i], 1e-12, "ray1.direction")
        }

        let gotRays = try CameraGeometry.triangulateRays(
            cam1: cam, T1: T1, u1: px1[0], v1: px1[1],
            cam2: cam, T2: T2, u2: px2[0], v2: px2[1])
        let expRays = tri["rays"] as! [String: Any]
        let expPt = doubles(expRays["point"]!)
        for i in 0..<3 { assertClose(gotRays.point[i], expPt[i], 1e-9, "triangulate.point") }
        assertClose(gotRays.skewM, (expRays["skew_m"] as! NSNumber).doubleValue, 1e-9, "triangulate.skewM")
        assertClose(gotRays.angleDeg, (expRays["angle_deg"] as! NSNumber).doubleValue, 1e-9, "triangulate.angleDeg")
        assertClose(gotRays.depth1M, (expRays["depth1_m"] as! NSNumber).doubleValue, 1e-9, "triangulate.depth1M")
        assertClose(gotRays.depth2M, (expRays["depth2_m"] as! NSNumber).doubleValue, 1e-9, "triangulate.depth2M")

        let gotTips = try Locate.triangulateTips(
            cal1: calibration, T1: T1, u1: px1[0], v1: px1[1], w1: 810, h1: 1440, turn1: 0,
            cal2: calibration, T2: T2, u2: px2[0], v2: px2[1], w2: 810, h2: 1440, turn2: 0,
            planeZ: 0.02)
        let expTips = tri["tips"] as! [String: Any]
        let expTip = doubles(expTips["tip"]!)
        for i in 0..<3 { assertClose(gotTips.tip[i], expTip[i], 1e-9, "triangulateTips.tip") }
        assertClose(gotTips.heightM, (expTips["height_m"] as! NSNumber).doubleValue, 1e-9, "triangulateTips.heightM")
    }
}

final class ArmModelTests: XCTestCase {
    func testForwardKinematics() {
        let fixture = fixtureJSON("arm")
        for case_ in fixture["fk"] as! [Any] {
            let dict = case_ as! [String: Any]
            let q = doubles(dict["q"]!)
            let fk = ArmModel.forward(q)
            let position = doubles(dict["position"]!)
            for i in 0..<3 { assertClose(fk.position[i], position[i], 1e-9, "fk.position") }
            assertMatrixClose(fk.rotation, matrix(dict["rotation"]!), 1e-9, "fk.rotation")
        }
    }

    func testReachBands() {
        let fixture = fixtureJSON("arm")
        for case_ in fixture["bands"] as! [Any] {
            let dict = case_ as! [String: Any]
            let planeZ = (dict["planeZ"] as! NSNumber).doubleValue
            let hoverM = (dict["hoverM"] as! NSNumber).doubleValue
            let tipM = (dict["tipM"] as! NSNumber).doubleValue
            let toolAxis = dict["toolAxis"] as? String
            let band = ArmModel.computeReachBand(planeZ: planeZ, hoverM: hoverM, tipM: tipM, toolAxis: toolAxis)
            if dict["band"] is NSNull {
                XCTAssertNil(band)
                continue
            }
            let expected = dict["band"] as! [String: Any]
            XCTAssertNotNil(band)
            guard let band else { continue }
            // The IK scan is seeded and iterative; ulp-level libm differences
            // can move a boundary by one 1 cm step at most.
            assertClose(band.inner, (expected["inner"] as! NSNumber).doubleValue, 0.0101, "band.inner")
            assertClose(band.outer, (expected["outer"] as! NSNumber).doubleValue, 0.0101, "band.outer")
            assertClose(band.sector, (expected["sector"] as! NSNumber).doubleValue, 1e-12, "band.sector")
            assertClose(band.tipHeight, (expected["tipHeight"] as! NSNumber).doubleValue, 1e-12, "band.tipHeight")
            assertClose(band.flangeZ, (expected["flangeZ"] as! NSNumber).doubleValue, 1e-12, "band.flangeZ")
            XCTAssertEqual(band.toolAxis, expected["toolAxis"] as? String)
            assertClose(band.nominalPitchDeg, (expected["nominalPitchDeg"] as! NSNumber).doubleValue, 1e-12, "band.nominalPitchDeg")
            assertClose(band.extendedPitchDeg, (expected["extendedPitchDeg"] as! NSNumber).doubleValue, 1e-12, "band.extendedPitchDeg")
            if expected["nominal"] is NSNull {
                XCTAssertNil(band.nominal)
            } else if let nom = expected["nominal"] as? [String: Any] {
                XCTAssertNotNil(band.nominal)
                assertClose(band.nominal!.inner, (nom["inner"] as! NSNumber).doubleValue, 0.0101, "band.nominal.inner")
                assertClose(band.nominal!.outer, (nom["outer"] as! NSNumber).doubleValue, 0.0101, "band.nominal.outer")
            }
            print("band(\(planeZ), \(hoverM), \(tipM), \(toolAxis ?? "current")): swift \(band.inner)-\(band.outer) vs js \(expected["inner"]!)-\(expected["outer"]!)")
        }
    }

    func testReverseTargetsAndAPIModels() throws {
        let fixture = fixtureJSON("arm")
        let rev = fixture["reverseTargets"] as! [String: Any]
        let inputData = try JSONSerialization.data(withJSONObject: rev["input"]!)
        let expectedData = try JSONSerialization.data(withJSONObject: rev["output"]!)
        let input = try JSONDecoder().decode([TipTarget].self, from: inputData)
        let expected = try JSONDecoder().decode([TipTarget].self, from: expectedData)
        let got = Locate.reverseTargets(input)
        XCTAssertEqual(got, expected)

        // Verify SequenceRequest encoding and SequenceResponse advice decoding.
        let req = SequenceRequest(targets: got, options: SequenceOptions(toolAxis: "x+", entry: "vertical"))
        let reqData = try JSONEncoder().encode(req)
        let reqObj = try JSONSerialization.jsonObject(with: reqData) as! [String: Any]
        let opts = reqObj["options"] as! [String: String]
        XCTAssertEqual(opts["tool_axis"], "x+")
        XCTAssertEqual(opts["entry"], "vertical")

        let respJSON = """
        {"ok":false,"error":"IK failed","advice":{"kind":"tip","marker":2,"tip":[0.32,0.11,0.04],"distance_mm":14.2,"tool_axis":"x+"}}
        """.data(using: .utf8)!
        let resp = try JSONDecoder().decode(SequenceResponse.self, from: respJSON)
        XCTAssertEqual(resp.ok, false)
        XCTAssertEqual(resp.advice?.kind, "tip")
        XCTAssertEqual(resp.advice?.marker, 2)
        XCTAssertEqual(resp.advice?.tip, [0.32, 0.11, 0.04])
        XCTAssertEqual(resp.advice?.distanceMm, 14.2)
        XCTAssertEqual(resp.advice?.toolAxis, "x+")

        let healthJSON = """
        {
          "ok":true,"plane_z":0.0,"hover_m":0.04,"min_z":0.04,"vertical_hover_m":0.0,"vertical_min_z":0.0,
          "mode":"handheld","whip":"http://host/whip","whip2":"http://host/whip2",
          "rig":{"fingerprint":"fp1"},"rig2":{"fingerprint":"fp2"},
          "cameras":{
            "cam1":{"mode":"handheld","whip":"/whip","whep":"/whep","rig":true},
            "cam2":{"mode":"fixed","whip":"/whip2","whep":"/whep2","rig":true}
          }
        }
        """.data(using: .utf8)!
        let health = try JSONDecoder().decode(Health.self, from: healthJSON)
        XCTAssertEqual(health.hoverM, 0.04)
        XCTAssertEqual(health.verticalHoverM, 0.0)
        XCTAssertEqual(health.verticalMinZ, 0.0)
        XCTAssertEqual(health.effectiveMode(for: "cam1"), "handheld")
        XCTAssertEqual(health.effectiveMode(for: "cam2"), "fixed")
        XCTAssertEqual(health.rigInfo(for: "cam1")?.fingerprint, "fp1")
        XCTAssertEqual(health.rigInfo(for: "cam2")?.fingerprint, "fp2")
        XCTAssertFalse(health.whipDisabled(for: "cam1"))
        XCTAssertFalse(health.whipDisabled(for: "cam2"))

        let reachJSON = """
        {
          "ok":true,"camera":"cam1","mode":"handheld","plane_z":0.0,"hover_m":0.04,"tip_m":0.121,
          "calibration":{"K":[[1000,0,405],[0,1000,720],[0,0,1]],"dist":[],"image_size":[810,1440]},
          "markers":[
            {"size_m":0.05,"at":[0.14,0,0.06],"yaw_deg":180,"id":0,"mode":"vertical"},
            {"size_m":0.06,"at":[0.22,-0.05,0.0],"yaw_deg":30,"id":2,"mode":"flat"}
          ],
          "cameras":{
            "cam1":{"mode":"handheld","T_base_cam":[[1,0,0,0.1],[0,1,0,0.2],[0,0,1,0.5],[0,0,0,1]]},
            "cam2":{"mode":"fixed","T_base_cam":[[1,0,0,-0.3],[0,1,0,0.4],[0,0,1,0.6],[0,0,0,1]]}
          }
        }
        """.data(using: .utf8)!
        let reach = try JSONDecoder().decode(ReachConfig.self, from: reachJSON)
        XCTAssertEqual(reach.configuredMarkers().count, 2)
        XCTAssertEqual(reach.configuredMarkers()[1].id, 2)
        XCTAssertEqual(reach.configuredMarkers()[1].effectiveMode, "flat")
        XCTAssertEqual(reach.fixedPose(for: "cam1")?[0][3], 0.1)
        XCTAssertEqual(reach.fixedPose(for: "cam2")?[0][3], -0.3)
    }
}

final class ArucoTests: XCTestCase {
    func loadGray(_ name: String, width: Int, height: Int) -> GrayImage {
        let data = try! Data(contentsOf: fixtureURL(name + ".gray"))
        XCTAssertEqual(data.count, width * height)
        return GrayImage(data: [UInt8](data), width: width, height: height)
    }

    func runFixture(_ name: String) {
        let meta = fixtureJSON(name)
        let width = (meta["width"] as! NSNumber).intValue
        let height = (meta["height"] as! NSNumber).intValue
        let gray = loadGray(name, width: width, height: height)
        let calibration = calibrationFrom(meta["calibration"]!)
        let marker = markerFrom(meta["marker"]!)
        let allowedIds = (meta["allowed_ids"] as? [Any])?.map { ($0 as! NSNumber).intValue }
        let expectedId = (meta["detect_id"] as? NSNumber)?.intValue ?? (marker.id ?? 0)

        // 1. detection: same id and corners as the JS detector
        guard let found = ArucoDetector.detectFrame(gray, allowedIds: allowedIds) else {
            return XCTFail(name + ": Swift detector found nothing")
        }
        XCTAssertEqual(found.id, expectedId, name + " tag id")
        let expectedCorners = pairs(meta["detect_corners"]!)
        for i in 0..<4 {
            assertClose(found.corners[i].0, expectedCorners[i].0, 0.5, name + " corner \(i).x")
            assertClose(found.corners[i].1, expectedCorners[i].1, 0.5, name + " corner \(i).y")
        }

        // 2. pose from the JS corners: same solve as JS
        let jsPose = meta["pose"] as! [String: Any]
        guard let pose = ArucoPose.poseFromCorners(corners: expectedCorners, calibration: calibration,
                                                   marker: marker, planeZ: 0) else {
            return XCTFail(name + ": Swift pose solve failed")
        }
        assertMatrixClose(pose.TBaseCam, matrix(jsPose["T_base_cam"]!), 1e-5, name + " T_base_cam")
        assertClose(pose.rms, (jsPose["rms"] as! NSNumber).doubleValue, 1e-4, name + " rms")

        // 3. the recovered pose is close to the render's ground truth
        let truth = matrix(meta["true_T_base_cam"]!)
        let dp = V3.norm(V3.sub(M4.translation(pose.TBaseCam), M4.translation(truth)))
        XCTAssertLessThan(dp, 0.06, name + ": position error \(dp) m")

        // 4. the full eye pipeline (detect + refine + pose) on the same frame
        // Pass a multi-marker list when testing non-zero IDs to exercise multi-tag matching.
        let decoy = MarkerConfig(sizeM: 0.05, at: [0.14, 0, 0.06], yawDeg: 180, id: expectedId == 0 ? 1 : 0)
        guard let eye = ArucoEye.detect(full: gray, downscaled: gray, calibration: calibration,
                                        markers: [decoy, marker], planeZ: 0) else {
            return XCTFail(name + ": Swift eye pipeline failed")
        }
        XCTAssertEqual(eye.id, expectedId, name + ": eye id")
        XCTAssertEqual(eye.mode, marker.effectiveMode, name + ": eye mode")
        let dEye = V3.norm(V3.sub(M4.translation(eye.TBaseCam), M4.translation(truth)))
        XCTAssertLessThan(dEye, 0.06, name + ": eye position error \(dEye) m")
        XCTAssertLessThan(eye.rmsPx, 1.0, name + ": eye rms")

        // 5. locate: tipTarget through the JS pose, all four turns + resized + unknown turn
        let T = matrix(jsPose["T_base_cam"]!)
        for case_ in meta["locate"] as! [Any] {
            let dict = case_ as! [String: Any]
            let turn = (dict["turn"] as? NSNumber)?.intValue
            let vw = (dict["vw"] as! NSNumber).intValue
            let vh = (dict["vh"] as! NSNumber).intValue
            let uv = doubles(dict["uv"]!)
            let heightM = (dict["height"] as! NSNumber).doubleValue
            if let error = dict["error"] as? String {
                XCTAssertThrowsError(try Locate.tipTarget(calibration: calibration, T: T, u: uv[0], v: uv[1],
                                                          planeZ: 0, tapHeight: heightM,
                                                          videoWidth: vw, videoHeight: vh, turn: turn)) {
                    XCTAssertEqual("\($0)", error)
                }
            } else {
                let expected = dict["target"] as! [String: Any]
                let target = try! Locate.tipTarget(calibration: calibration, T: T, u: uv[0], v: uv[1],
                                                   planeZ: 0, tapHeight: heightM,
                                                   videoWidth: vw, videoHeight: vh, turn: turn)
                let tip = doubles(expected["tip"]!)
                for i in 0..<3 { assertClose(target.tip[i], tip[i], 1e-9, name + " tip[\(i)] turn \(String(describing: turn))") }
                XCTAssertEqual(target.turn, (expected["turn"] as! NSNumber).intValue)
            }
        }
        print(name + ": detect + pose + eye + locate OK (rms \(String(format: "%.3f", eye.rmsPx)) px)")
    }

    func testTagFront() { runFixture("tag_front") }
    func testTagMerged() { runFixture("tag_merged") }
    func testTagOblique() { runFixture("tag_oblique") }
    func testTagId1Vertical() { runFixture("tag_id1_vertical") }
    func testTagId2Flat() { runFixture("tag_id2_flat") }
}
