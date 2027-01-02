/* WebGL1 full-3D CAD renderer for the ReBot B601-RS SolidWorks STL meshes.
 *
 * Loads `/cad/manifest.json` (parsed from `ReBot_Arm_RS.urdf`) and streams the
 * 25 binary STL visual meshes from `/cad/meshes/<name>`, posing every link and
 * both prismatic gripper fingers using the exact URDF kinematic tree.
 *
 * Produces a transparent hardware-depth-buffered WebGL canvas whose camera
 * matrix aligns sub-pixel for sub-pixel with `fused-view.js` in both 3D Orbit
 * and Top-Down BEV modes.
 */
(function () {
  "use strict";

  const G = (typeof window !== "undefined" && window.ReachGeometry)
    || (typeof require === "function" ? require("./geometry.js") : null);
  if (!G) throw new Error("reach geometry is not loaded");

  const clamp = G.clamp;

  /* ---------------------------------------------- 4x4 matrix math (col-major) */

  function mat4FromRt(R, t) {
    // WebGL column-major 4x4 from row-major 3x3 R and 3-vec t.
    return new Float32Array([
      R[0][0], R[1][0], R[2][0], 0,
      R[0][1], R[1][1], R[2][1], 0,
      R[0][2], R[1][2], R[2][2], 0,
      t[0],    t[1],    t[2],    1,
    ]);
  }

  function mat4Mul(a, b) {
    // Column-major 4x4 multiplication: out = a * b.
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col += 1) {
      const b0 = b[col * 4];
      const b1 = b[col * 4 + 1];
      const b2 = b[col * 4 + 2];
      const b3 = b[col * 4 + 3];
      out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
      out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
      out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  /* ------------------------------ View-Projection matching fused-view.js */

  function makeOrbitViewProj(cam, near, far) {
    const n = near || 0.03;
    const f = far || 8.0;
    const r = cam.right;
    const u = cam.up;
    const fwd = cam.forward;
    const e = cam.eye;
    const sx = (2.0 * cam.focal) / Math.max(1, cam.width);
    const sy = (2.0 * cam.focal) / Math.max(1, cam.height);
    const a = (f + n) / (f - n);
    const b = (-2.0 * f * n) / (f - n);

    const er = -(r[0] * e[0] + r[1] * e[1] + r[2] * e[2]);
    const eu = -(u[0] * e[0] + u[1] * e[1] + u[2] * e[2]);
    const ef = -(fwd[0] * e[0] + fwd[1] * e[1] + fwd[2] * e[2]);

    // Row 0: sx * (r . P + er)
    // Row 1: sy * (u . P + eu)
    // Row 2: a  * (fwd . P + ef) + b
    // Row 3: 1  * (fwd . P + ef)
    return new Float32Array([
      sx * r[0], sy * u[0], a * fwd[0], fwd[0],
      sx * r[1], sy * u[1], a * fwd[1], fwd[1],
      sx * r[2], sy * u[2], a * fwd[2], fwd[2],
      sx * er,   sy * eu,   a * ef + b, ef,
    ]);
  }

  function makeTopDownViewProj(view, width, height) {
    // Matches projectTopDown:
    //   sx = W/2 - (y - centerY) * scale  =>  x_ndc = (-2 * scale / W) * (y - centerY)
    //   sy = H/2 - (x - centerX) * scale  =>  y_ndc = (+2 * scale / H) * (x - centerX)
    //   higher z is closer to viewer (z_ndc = -1 at z=+1.2, +1 at z=-0.3)
    const kx = (2.0 * view.scale) / Math.max(1, height);
    const ky = (-2.0 * view.scale) / Math.max(1, width);
    const zTop = 1.2;
    const zBot = -0.3;
    const kz = -2.0 / (zTop - zBot);
    const tz = (zTop + zBot) / (zTop - zBot);
    return new Float32Array([
      0,  kx, 0,  0,
      ky, 0,  0,  0,
      0,  0,  kz, 0,
      -ky * view.centerY, -kx * view.centerX, tz, 1,
    ]);
  }

  /* -------------------------------------------- URDF full link transforms */

  function gripperSlideFromQ(q, gripperCfg) {
    if (!Array.isArray(q) || q.length < 7 || !Number.isFinite(Number(q[6]))) {
      return 0.024; // neutral half-open jaw visual when motor 7 is unavailable
    }
    const cfg = gripperCfg || {};
    const closed = Number.isFinite(Number(cfg.motor7_closed)) ? Number(cfg.motor7_closed) : 0.0;
    const radPerMm = Number(cfg.rad_per_mm) > 1e-6 ? Number(cfg.rad_per_mm) : 0.0412;
    const widthMm = clamp((Number(q[6]) - closed) / radPerMm, 0, 100);
    return clamp((widthMm * 0.001) * 0.5, 0.0, 0.05);
  }

  function computeLinkTransforms(joints, q, gripperCfg, basePose, jointOrder) {
    const qArr = Array.isArray(q) ? q : [0, 0, 0, 0, 0, 0];
    const order = (Array.isArray(jointOrder) && jointOrder.length)
      ? jointOrder
      : ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"];
    const jointAngle = {};
    for (let i = 0; i < order.length; i += 1) {
      const name = order[i];
      if (i < qArr.length && Number.isFinite(Number(qArr[i]))) {
        jointAngle[name] = Number(qArr[i]);
      } else if (name === "gripper" && gripperCfg && Number.isFinite(Number(gripperCfg.default_rad))) {
        jointAngle[name] = Number(gripperCfg.default_rad);
      } else {
        jointAngle[name] = 0;
      }
    }
    const slide = gripperSlideFromQ(qArr, gripperCfg);

    const hasBasePose = Array.isArray(basePose) && basePose.length >= 6;
    const frames = {
      base_link: hasBasePose
        ? {
          R: G.rpyToMatrix([Number(basePose[3]) || 0, Number(basePose[4]) || 0, Number(basePose[5]) || 0]),
          t: [Number(basePose[0]) || 0, Number(basePose[1]) || 0, Number(basePose[2]) || 0],
        }
        : { R: G.identity(), t: [0, 0, 0] },
    };
    let pending = Array.isArray(joints) ? joints.slice() : [];
    const maxPasses = pending.length;
    for (let pass = 0; pass < maxPasses && pending.length > 0; pass += 1) {
      let progressed = false;
      const nextPending = [];
      for (let i = 0; i < pending.length; i += 1) {
        const j = pending[i];
        const parent = frames[j.parent];
        if (!parent) {
          nextPending.push(j);
          continue;
        }
        const offset = G.matVec(parent.R, j.xyz || [0, 0, 0]);
        let t = [
          parent.t[0] + offset[0],
          parent.t[1] + offset[1],
          parent.t[2] + offset[2],
        ];
        const fixedR = j._fixedR || (j._fixedR = G.rpyToMatrix(j.rpy || [0, 0, 0]));
        let R = G.matMul(parent.R, fixedR);
        if (j.type === "revolute" || j.type === "continuous") {
          const angle = Object.prototype.hasOwnProperty.call(jointAngle, j.name)
            ? jointAngle[j.name] : 0;
          R = G.matMul(R, G.axisAngle(j.axis || [0, 0, 1], angle));
        } else if (j.type === "prismatic") {
          const ax = j.axis || [0, 0, 1];
          const disp = G.matVec(R, [ax[0] * slide, ax[1] * slide, ax[2] * slide]);
          t = [t[0] + disp[0], t[1] + disp[1], t[2] + disp[2]];
        }
        frames[j.child] = { R: R, t: t };
        progressed = true;
      }
      pending = nextPending;
      if (!progressed) break;
    }
    const matrices = {};
    for (const name of Object.keys(frames)) {
      matrices[name] = mat4FromRt(frames[name].R, frames[name].t);
    }
    return { frames: frames, matrices: matrices };
  }

  /* --------------------------------------------------- binary STL parser */

  function parseBinaryStl(buffer) {
    if (!buffer || buffer.byteLength < 84) {
      throw new Error("STL buffer too short");
    }
    const view = new DataView(buffer);
    const triCount = view.getUint32(80, true);
    const expected = 84 + triCount * 50;
    if (triCount === 0 || buffer.byteLength < expected) {
      throw new Error("invalid or truncated binary STL (" + triCount + " tris)");
    }
    // Interleaved [px, py, pz, nx, ny, nz] * 3 vertices per triangle = 18 floats.
    const data = new Float32Array(triCount * 18);
    let offset = 84;
    let out = 0;
    for (let i = 0; i < triCount; i += 1) {
      let nx = view.getFloat32(offset, true);
      let ny = view.getFloat32(offset + 4, true);
      let nz = view.getFloat32(offset + 8, true);
      const ax = view.getFloat32(offset + 12, true);
      const ay = view.getFloat32(offset + 16, true);
      const az = view.getFloat32(offset + 20, true);
      const bx = view.getFloat32(offset + 24, true);
      const by = view.getFloat32(offset + 28, true);
      const bz = view.getFloat32(offset + 32, true);
      const cx = view.getFloat32(offset + 36, true);
      const cy = view.getFloat32(offset + 40, true);
      const cz = view.getFloat32(offset + 44, true);
      offset += 50;

      const nLen = Math.hypot(nx, ny, nz);
      if (nLen < 1e-6) {
        const ux = bx - ax, uy = by - ay, uz = bz - az;
        const vx = cx - ax, vy = cy - ay, vz = cz - az;
        nx = uy * vz - uz * vy;
        ny = uz * vx - ux * vz;
        nz = ux * vy - uy * vx;
        const cl = Math.hypot(nx, ny, nz) || 1;
        nx /= cl; ny /= cl; nz /= cl;
      } else {
        nx /= nLen; ny /= nLen; nz /= nLen;
      }

      data[out++] = ax; data[out++] = ay; data[out++] = az;
      data[out++] = nx; data[out++] = ny; data[out++] = nz;
      data[out++] = bx; data[out++] = by; data[out++] = bz;
      data[out++] = nx; data[out++] = ny; data[out++] = nz;
      data[out++] = cx; data[out++] = cy; data[out++] = cz;
      data[out++] = nx; data[out++] = ny; data[out++] = nz;
    }
    return { vertexCount: triCount * 3, triCount: triCount, interleaved: data };
  }

  /* --------------------------------------------------- WebGL1 CAD engine */

  const VERT_SRC = [
    "attribute vec3 aPos;",
    "attribute vec3 aNorm;",
    "uniform mat4 uViewProj;",
    "uniform mat4 uModel;",
    "varying vec3 vWorldPos;",
    "varying vec3 vWorldNorm;",
    "void main() {",
    "  vec4 wp = uModel * vec4(aPos, 1.0);",
    "  vWorldPos = wp.xyz;",
    "  vWorldNorm = normalize(mat3(uModel) * aNorm);",
    "  gl_Position = uViewProj * wp;",
    "}",
  ].join("\n");

  const FRAG_SRC = [
    "precision mediump float;",
    "uniform vec4 uColor;",
    "uniform float uSpec;",
    "uniform float uShininess;",
    "uniform vec3 uEye;",
    "varying vec3 vWorldPos;",
    "varying vec3 vWorldNorm;",
    "void main() {",
    "  vec3 N = normalize(vWorldNorm);",
    "  if (!gl_FrontFacing) N = -N;",
    "  vec3 V = normalize(uEye - vWorldPos);",
    "  // Soft hemisphere ambient + upper key light + cool rim light so dark",
    "  // motors and bright CNC silver both keep crisp 3D silhouettes.",
    "  vec3 sky = vec3(0.42, 0.46, 0.52);",
    "  vec3 gnd = vec3(0.14, 0.16, 0.20);",
    "  vec3 amb = mix(gnd, sky, N.z * 0.5 + 0.5);",
    "  vec3 L1 = normalize(vec3(0.45, 0.65, 0.85));",
    "  vec3 L2 = normalize(vec3(-0.65, -0.55, 0.45));",
    "  float diff1 = max(dot(N, L1), 0.0);",
    "  float diff2 = max(dot(N, L2), 0.0);",
    "  vec3 H1 = normalize(L1 + V);",
    "  float spec1 = pow(max(dot(N, H1), 0.0), uShininess) * uSpec;",
    "  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.5) * 0.14;",
    "  // Lift near-black plastics/motors slightly so CAD details remain legible.",
    "  vec3 baseCol = max(uColor.rgb, vec3(0.085, 0.095, 0.105));",
    "  vec3 col = baseCol * (amb * 0.95 + diff1 * 0.78 + diff2 * 0.30)",
    "           + vec3(1.0, 0.99, 0.96) * spec1",
    "           + vec3(0.55, 0.72, 0.95) * rim;",
    "  gl_FragColor = vec4(col * uColor.a, uColor.a);",
    "}",
  ].join("\n");

  const OBJ_VERT_SRC = [
    "attribute vec3 aPos;",
    "attribute vec3 aNorm;",
    "attribute vec3 aCol;",
    "uniform mat4 uViewProj;",
    "varying vec3 vWorldPos;",
    "varying vec3 vWorldNorm;",
    "varying vec3 vCol;",
    "void main() {",
    "  vWorldPos = aPos;",
    "  vWorldNorm = aNorm;",
    "  vCol = aCol;",
    "  gl_Position = uViewProj * vec4(aPos, 1.0);",
    "}",
  ].join("\n");

  const OBJ_FRAG_SRC = [
    "precision mediump float;",
    "uniform vec3 uEye;",
    "varying vec3 vWorldPos;",
    "varying vec3 vWorldNorm;",
    "varying vec3 vCol;",
    "void main() {",
    "  vec3 N = normalize(vWorldNorm);",
    "  if (!gl_FrontFacing) N = -N;",
    "  vec3 V = normalize(uEye - vWorldPos);",
    "  vec3 sky = vec3(0.56, 0.58, 0.62);",
    "  vec3 gnd = vec3(0.24, 0.25, 0.28);",
    "  vec3 amb = mix(gnd, sky, N.z * 0.5 + 0.5);",
    "  vec3 L1 = normalize(vec3(0.45, 0.65, 0.85));",
    "  vec3 L2 = normalize(vec3(-0.65, -0.55, 0.45));",
    "  float diff1 = max(dot(N, L1), 0.0);",
    "  float diff2 = max(dot(N, L2), 0.0);",
    "  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.09;",
    "  vec3 col = vCol * (amb * 0.92 + diff1 * 0.62 + diff2 * 0.24) + vec3(0.75, 0.84, 0.95) * rim;",
    "  gl_FragColor = vec4(col, 1.0);",
    "}",
  ].join("\n");

  const TABLE_VERT_SRC = [
    "attribute vec3 aPos;",
    "attribute vec2 aUv;",
    "uniform mat4 uViewProj;",
    "varying vec2 vUv;",
    "void main() {",
    "  vUv = aUv;",
    "  gl_Position = uViewProj * vec4(aPos, 1.0);",
    "}",
  ].join("\n");

  const TABLE_FRAG_SRC = [
    "precision mediump float;",
    "uniform sampler2D uTex;",
    "varying vec2 vUv;",
    "void main() {",
    "  vec4 c = texture2D(uTex, vUv);",
    "  gl_FragColor = vec4(c.rgb, 1.0);",
    "}",
  ].join("\n");

  const decodeBase64Bytes = G.decodeBase64Bytes;

  // Expand compact 7-byte surface voxels ([ix, iy, iz, face_mask, r, g, b]) into
  // a single interleaved WebGL Float32Array [px, py, pz, nx, ny, nz, r, g, b].
  function buildVoxelMeshGeometry(meshes) {
    if (!Array.isArray(meshes) || !meshes.length) {
      return { interleaved: new Float32Array(0), vertexCount: 0, triCount: 0 };
    }
    const decoded = [];
    let totalFaces = 0;
    for (let m = 0; m < meshes.length; m += 1) {
      const doc = meshes[m];
      if (!doc || !Array.isArray(doc.origin) || doc.origin.length < 3) continue;
      const step = Number(doc.step) || 0;
      if (step <= 0) continue;
      const bytes = doc.bytes instanceof Uint8Array
        ? doc.bytes
        : decodeBase64Bytes(doc.voxels_b64);
      const nVox = Math.floor(bytes.length / 7);
      if (nVox <= 0) continue;
      for (let i = 0; i < nVox; i += 1) {
        let mask = bytes[i * 7 + 3] & 0x3f;
        while (mask) {
          totalFaces += 1;
          mask &= (mask - 1);
        }
      }
      decoded.push({ origin: doc.origin, step: step, bytes: bytes, nVox: nVox });
    }
    if (totalFaces === 0) {
      return { interleaved: new Float32Array(0), vertexCount: 0, triCount: 0 };
    }
    const data = new Float32Array(totalFaces * 6 * 9);
    let out = 0;
    function emitQuad(ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz, nx, ny, nz, r, g, b) {
      // Tri 1: a, b, c
      data[out++] = ax; data[out++] = ay; data[out++] = az;
      data[out++] = nx; data[out++] = ny; data[out++] = nz;
      data[out++] = r;  data[out++] = g;  data[out++] = b;
      data[out++] = bx; data[out++] = by; data[out++] = bz;
      data[out++] = nx; data[out++] = ny; data[out++] = nz;
      data[out++] = r;  data[out++] = g;  data[out++] = b;
      data[out++] = cx; data[out++] = cy; data[out++] = cz;
      data[out++] = nx; data[out++] = ny; data[out++] = nz;
      data[out++] = r;  data[out++] = g;  data[out++] = b;
      // Tri 2: a, c, d
      data[out++] = ax; data[out++] = ay; data[out++] = az;
      data[out++] = nx; data[out++] = ny; data[out++] = nz;
      data[out++] = r;  data[out++] = g;  data[out++] = b;
      data[out++] = cx; data[out++] = cy; data[out++] = cz;
      data[out++] = nx; data[out++] = ny; data[out++] = nz;
      data[out++] = r;  data[out++] = g;  data[out++] = b;
      data[out++] = dx; data[out++] = dy; data[out++] = dz;
      data[out++] = nx; data[out++] = ny; data[out++] = nz;
      data[out++] = r;  data[out++] = g;  data[out++] = b;
    }

    for (let m = 0; m < decoded.length; m += 1) {
      const item = decoded[m];
      const ox = Number(item.origin[0]);
      const oy = Number(item.origin[1]);
      const oz = Number(item.origin[2]);
      const step = item.step;
      const h = step * 0.506;
      const bytes = item.bytes;
      for (let i = 0; i < item.nVox; i += 1) {
        const off = i * 7;
        const ix = bytes[off];
        const iy = bytes[off + 1];
        const iz = bytes[off + 2];
        const mask = bytes[off + 3];
        if (!mask) continue;
        // Subtle table-contact ambient occlusion on the lowest slices.
        const ao = iz < 5 ? (0.86 + 0.028 * iz) : 1.0;
        const r = (bytes[off + 4] / 255.0) * ao;
        const g = (bytes[off + 5] / 255.0) * ao;
        const b = (bytes[off + 6] / 255.0) * ao;
        const vx = ox + ix * step;
        const vy = oy + iy * step;
        const vz = oz + iz * step;
        const x0 = vx - h, x1 = vx + h;
        const y0 = vy - h, y1 = vy + h;
        const z0 = vz - h, z1 = vz + h;

        if (mask & 1) { // +X
          emitQuad(x1, y0, z0, x1, y1, z0, x1, y1, z1, x1, y0, z1, 1, 0, 0, r, g, b);
        }
        if (mask & 2) { // -X
          emitQuad(x0, y1, z0, x0, y0, z0, x0, y0, z1, x0, y1, z1, -1, 0, 0, r, g, b);
        }
        if (mask & 4) { // +Y
          emitQuad(x1, y1, z0, x0, y1, z0, x0, y1, z1, x1, y1, z1, 0, 1, 0, r, g, b);
        }
        if (mask & 8) { // -Y
          emitQuad(x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, 0, -1, 0, r, g, b);
        }
        if (mask & 16) { // +Z
          emitQuad(x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1, 0, 0, 1, r, g, b);
        }
        if (mask & 32) { // -Z
          emitQuad(x0, y1, z0, x1, y1, z0, x1, y0, z0, x0, y0, z0, 0, 0, -1, r, g, b);
        }
      }
    }
    return {
      interleaved: data,
      vertexCount: totalFaces * 6,
      triCount: totalFaces * 2,
    };
  }

  function materialParams(materialName, rgba) {
    const name = String(materialName || "");
    const color = Array.isArray(rgba) && rgba.length >= 4
      ? [Number(rgba[0]), Number(rgba[1]), Number(rgba[2]), Number(rgba[3])]
      : [0.7, 0.7, 0.7, 1.0];
    if (name.includes("silver")) {
      return { rgba: color, spec: 0.48, shininess: 42.0 };
    }
    if (name.includes("green")) {
      return { rgba: color, spec: 0.24, shininess: 24.0 };
    }
    if (name.includes("sts3215")) {
      return { rgba: color, spec: 0.28, shininess: 32.0 };
    }
    if (name.includes("3d_printed")) {
      return { rgba: color, spec: 0.22, shininess: 22.0 };
    }
    return { rgba: color, spec: 0.22, shininess: 28.0 };
  }

  function create(options) {
    const opts = options || {};
    const onProgress = typeof opts.onProgress === "function" ? opts.onProgress : function () {};
    const token = typeof opts.token === "function" ? opts.token : (() => "");

    const glCanvas = document.createElement("canvas");
    const gl = glCanvas.getContext("webgl", {
      alpha: true,
      antialias: true,
      depth: true,
      premultipliedAlpha: true,
      preserveDrawingBuffer: false,
    });

    let program = null;
    let loc = null;
    let objProgram = null;
    let objLoc = null;
    let objVbo = null;
    let objVertexCount = 0;
    let tableProgram = null;
    let tableLoc = null;
    let tableVbo = null;
    let tableTex = null;
    let tableTexUploaded = false;
    let tableTexW = 0;
    let tableTexH = 0;
    let lastVpW = 0;
    let lastVpH = 0;
    let tableQuadKey = "";
    const tableQuadBuf = new Float32Array(4 * 5);
    const models = {};
    const vboCache = new Map(); // url -> Promise<{ buffer, vertexCount, triCount } | null>

    if (gl) {
      function compile(type, src) {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
          const msg = gl.getShaderInfoLog(s);
          gl.deleteShader(s);
          throw new Error("WebGL shader error: " + msg);
        }
        return s;
      }
      function linkProgram(vertSrc, fragSrc, bindings) {
        const vs = compile(gl.VERTEX_SHADER, vertSrc);
        const fs = compile(gl.FRAGMENT_SHADER, fragSrc);
        const prog = gl.createProgram();
        gl.attachShader(prog, vs);
        gl.attachShader(prog, fs);
        if (bindings) {
          for (const [name, idx] of bindings) gl.bindAttribLocation(prog, idx, name);
        }
        gl.linkProgram(prog);
        gl.deleteShader(vs);
        gl.deleteShader(fs);
        if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
          const msg = gl.getProgramInfoLog(prog);
          gl.deleteProgram(prog);
          throw new Error("WebGL link error: " + msg);
        }
        return prog;
      }
      function initGlResources() {
        gl.clearColor(0, 0, 0, 0);
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LESS);
        gl.disable(gl.CULL_FACE);
        try {
          program = linkProgram(VERT_SRC, FRAG_SRC, [["aPos", 0], ["aNorm", 1]]);
          loc = {
            aPos: gl.getAttribLocation(program, "aPos"),
            aNorm: gl.getAttribLocation(program, "aNorm"),
            uViewProj: gl.getUniformLocation(program, "uViewProj"),
            uModel: gl.getUniformLocation(program, "uModel"),
            uColor: gl.getUniformLocation(program, "uColor"),
            uSpec: gl.getUniformLocation(program, "uSpec"),
            uShininess: gl.getUniformLocation(program, "uShininess"),
            uEye: gl.getUniformLocation(program, "uEye"),
          };
        } catch (_err) {
          program = null;
        }
        try {
          objProgram = linkProgram(OBJ_VERT_SRC, OBJ_FRAG_SRC, [["aPos", 0], ["aNorm", 1], ["aCol", 2]]);
          objLoc = {
            aPos: gl.getAttribLocation(objProgram, "aPos"),
            aNorm: gl.getAttribLocation(objProgram, "aNorm"),
            aCol: gl.getAttribLocation(objProgram, "aCol"),
            uViewProj: gl.getUniformLocation(objProgram, "uViewProj"),
            uEye: gl.getUniformLocation(objProgram, "uEye"),
          };
          objVbo = gl.createBuffer();
        } catch (_err) {
          objProgram = null;
          objVbo = null;
        }
        try {
          tableProgram = linkProgram(TABLE_VERT_SRC, TABLE_FRAG_SRC, [["aPos", 0], ["aUv", 1]]);
          tableLoc = {
            aPos: gl.getAttribLocation(tableProgram, "aPos"),
            aUv: gl.getAttribLocation(tableProgram, "aUv"),
            uViewProj: gl.getUniformLocation(tableProgram, "uViewProj"),
            uTex: gl.getUniformLocation(tableProgram, "uTex"),
          };
          tableVbo = gl.createBuffer();
          tableTex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, tableTex);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        } catch (_err) {
          tableProgram = null;
          tableVbo = null;
          tableTex = null;
        }
      }
      glCanvas.addEventListener("webglcontextlost", (ev) => {
        ev.preventDefault();
        program = null;
        objProgram = null;
        tableProgram = null;
        objVbo = null;
        objVertexCount = 0;
        tableVbo = null;
        tableTex = null;
        tableTexUploaded = false;
        tableTexW = 0;
        tableTexH = 0;
        lastVpW = 0;
        lastVpH = 0;
        tableQuadKey = "";
        vboCache.clear();
        for (const k of Object.keys(models)) {
          models[k].parts = [];
          models[k].loadedCount = 0;
          models[k].totalTriangles = 0;
          models[k].loadPromise = null;
          models[k].state = "unavailable";
          models[k].errorMsg = "WebGL context lost";
        }
      });
      glCanvas.addEventListener("webglcontextrestored", () => {
        initGlResources();
        for (const k of Object.keys(models)) {
          models[k].parts = [];
          models[k].loadedCount = 0;
          models[k].totalTriangles = 0;
          models[k].loadPromise = null;
          models[k].state = program ? "idle" : "unavailable";
          models[k].errorMsg = program ? "" : "WebGL unavailable";
          emitProgress(k);
        }
      });
      initGlResources();
    }

    function getModel(kind) {
      const k = String(kind || "b601").toLowerCase();
      if (!models[k]) {
        models[k] = {
          kind: k,
          state: gl && program ? "idle" : "unavailable",
          errorMsg: gl && program ? "" : "WebGL unavailable",
          manifest: null,
          parts: [], // { link, mesh, buffer, vertexCount, rgba, spec, shininess, localMat }
          loadedCount: 0,
          totalCount: 0,
          totalTriangles: 0,
          loadPromise: null,
        };
      }
      return models[k];
    }
    // Ensure primary slot exists immediately.
    getModel("b601");

    function statusObj(kind) {
      const m = getModel(kind);
      return {
        state: m.state,
        loaded: m.loadedCount,
        total: m.totalCount,
        triangles: m.totalTriangles,
        error: m.errorMsg,
      };
    }

    function emitProgress(kind) {
      if (String(kind || "b601").toLowerCase() === "b601") onProgress(statusObj(kind));
    }

    async function fetchAuth(url) {
      if (typeof window !== "undefined" && window.RebotApi && window.RebotApi.request) {
        return window.RebotApi.request(url, {}, token);
      }
      const headers = {};
      const tok = token();
      if (tok) headers["X-Rebot-Token"] = tok;
      return fetch(url, { headers: headers });
    }

    function fetchVbo(url) {
      if (!gl || (gl.isContextLost && gl.isContextLost())) return Promise.resolve(null);
      if (vboCache.has(url)) return vboCache.get(url);
      const p = (async () => {
        try {
          const r = await fetchAuth(url);
          if (!r.ok) {
            vboCache.delete(url);
            return null;
          }
          const buf = await r.arrayBuffer();
          if (!gl || (gl.isContextLost && gl.isContextLost())) {
            vboCache.delete(url);
            return null;
          }
          const parsed = parseBinaryStl(buf);
          const vbo = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
          gl.bufferData(gl.ARRAY_BUFFER, parsed.interleaved, gl.STATIC_DRAW);
          return { buffer: vbo, vertexCount: parsed.vertexCount, triCount: parsed.triCount };
        } catch (err) {
          vboCache.delete(url);
          throw err;
        }
      })();
      vboCache.set(url, p);
      return p;
    }

    async function loadArm(kind) {
      const k = String(kind || "b601").toLowerCase();
      const m = getModel(k);
      if (m.state === "unavailable") return statusObj(k);
      if (m.loadPromise) return m.loadPromise;
      m.state = "loading";
      m.errorMsg = "";
      emitProgress(k);

      m.loadPromise = (async () => {
        try {
          const manifestUrl = k === "b601"
            ? "/cad/manifest.json"
            : ("/cad/manifest.json?arm=" + encodeURIComponent(k));
          const resp = await fetchAuth(manifestUrl);
          if (!resp.ok) throw new Error("manifest " + resp.status);
          m.manifest = await resp.json();
          if (!m.manifest || !m.manifest.available) {
            m.state = "unavailable";
            m.errorMsg = (m.manifest && m.manifest.error) || "CAD STL meshes not installed on host";
            emitProgress(k);
            return statusObj(k);
          }
          const visuals = (m.manifest.visuals || []).filter((v) => v && v.available && v.url);
          m.totalCount = visuals.length;
          m.loadedCount = 0;
          m.totalTriangles = 0;
          m.parts = [];
          emitProgress(k);

          // Deduplicate unique STL URLs so repeated meshes (e.g. 5x STS3215 servos)
          // are fetched and uploaded to WebGL only once, reporting incremental progress.
          const urlCounts = new Map();
          const uniqueUrls = [];
          for (const vis of visuals) {
            const prev = urlCounts.get(vis.url) || 0;
            if (!prev) uniqueUrls.push(vis.url);
            urlCounts.set(vis.url, prev + 1);
          }
          const BATCH = 4;
          for (let i = 0; i < uniqueUrls.length; i += BATCH) {
            await Promise.all(uniqueUrls.slice(i, i + BATCH).map(async (u) => {
              const gpu = await fetchVbo(u);
              if (gpu) {
                m.loadedCount = Math.min(m.totalCount, m.loadedCount + (urlCounts.get(u) || 1));
                emitProgress(k);
              }
            }));
          }
          if (gl.isContextLost() || !program) {
            m.parts = [];
            m.loadedCount = 0;
            m.totalTriangles = 0;
            m.state = "unavailable";
            m.loadPromise = null;
            emitProgress(k);
            return statusObj(k);
          }
          let builtCount = 0;
          for (const vis of visuals) {
            const gpu = await fetchVbo(vis.url);
            if (gl.isContextLost() || !program) {
              m.parts = [];
              m.loadedCount = 0;
              m.totalTriangles = 0;
              m.state = "unavailable";
              m.loadPromise = null;
              emitProgress(k);
              return statusObj(k);
            }
            if (!gpu) continue;
            const mat = materialParams(vis.material, vis.rgba);
            const hasOrigin = (vis.xyz && (vis.xyz[0] || vis.xyz[1] || vis.xyz[2]))
              || (vis.rpy && (vis.rpy[0] || vis.rpy[1] || vis.rpy[2]));
            const localMat = hasOrigin
              ? mat4FromRt(G.rpyToMatrix(vis.rpy || [0, 0, 0]), vis.xyz || [0, 0, 0])
              : null;
            m.parts.push({
              link: vis.link,
              mesh: vis.mesh,
              buffer: gpu.buffer,
              vertexCount: gpu.vertexCount,
              rgba: mat.rgba,
              spec: mat.spec,
              shininess: mat.shininess,
              localMat: localMat,
            });
            builtCount += 1;
            m.totalTriangles += gpu.triCount;
          }
          m.loadedCount = builtCount;
          m.state = m.parts.length > 0 ? "ready" : "unavailable";
          emitProgress(k);
          return statusObj(k);
        } catch (err) {
          m.state = "error";
          m.errorMsg = String((err && err.message) || err);
          m.loadPromise = null;
          emitProgress(k);
          return statusObj(k);
        }
      })();
      return m.loadPromise;
    }

    function load() { return loadArm("b601"); }

    function setObjectMeshes(meshes) {
      if (!gl || !objProgram || !objVbo || gl.isContextLost()) return;
      const geom = buildVoxelMeshGeometry(meshes);
      objVertexCount = geom.vertexCount;
      gl.bindBuffer(gl.ARRAY_BUFFER, objVbo);
      if (objVertexCount > 0) {
        gl.bufferData(gl.ARRAY_BUFFER, geom.interleaved, gl.DYNAMIC_DRAW);
      } else {
        gl.bufferData(gl.ARRAY_BUFFER, 0, gl.DYNAMIC_DRAW);
      }
    }

    function arraysClose(a, b) {
      const aArr = Array.isArray(a);
      const bArr = Array.isArray(b);
      if (aArr !== bArr) return false;
      if (!aArr) return true;
      if (a.length !== b.length) return false;
      for (let i = 0; i < a.length; i += 1) {
        if (Math.abs(Number(a[i]) - Number(b[i])) >= 1e-5) return false;
      }
      return true;
    }

    function drawModelParts(model, q, alpha, basePose) {
      let matrices = model._cachedMatrices;
      if (!matrices || !arraysClose(model._cachedQ, q) || !arraysClose(model._cachedBasePose, basePose)) {
        matrices = computeLinkTransforms(
          model.manifest.joints, q, model.manifest.gripper, basePose, model.manifest.joint_order
        ).matrices;
        model._cachedQ = Array.isArray(q) ? q.map(Number) : null;
        model._cachedBasePose = Array.isArray(basePose) ? basePose.map(Number) : null;
        model._cachedMatrices = matrices;
        model._cachedPartMats = new Array(model.parts.length);
        for (let i = 0; i < model.parts.length; i += 1) {
          const part = model.parts[i];
          const linkMat = matrices[part.link];
          model._cachedPartMats[i] = linkMat
            ? (part.localMat ? mat4Mul(linkMat, part.localMat) : linkMat)
            : null;
        }
      }
      const partMats = model._cachedPartMats;
      const stride = 6 * 4; // 6 floats = 24 bytes
      const aMul = Number.isFinite(Number(alpha)) ? Number(alpha) : 1.0;

      for (let i = 0; i < model.parts.length; i += 1) {
        const modelMat = partMats[i];
        if (!modelMat) continue;
        const part = model.parts[i];
        gl.uniformMatrix4fv(loc.uModel, false, modelMat);
        gl.uniform4f(loc.uColor, part.rgba[0], part.rgba[1], part.rgba[2], part.rgba[3] * aMul);
        gl.uniform1f(loc.uSpec, part.spec);
        gl.uniform1f(loc.uShininess, part.shininess);

        gl.bindBuffer(gl.ARRAY_BUFFER, part.buffer);
        gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, stride, 0);
        gl.vertexAttribPointer(loc.aNorm, 3, gl.FLOAT, false, stride, 12);
        gl.drawArrays(gl.TRIANGLES, 0, part.vertexCount);
      }
    }

    function ensureGlSize(widthPx, heightPx) {
      const w = Math.max(1, Math.round(widthPx));
      const h = Math.max(1, Math.round(heightPx));
      if (glCanvas.width !== w || glCanvas.height !== h) {
        glCanvas.width = w;
        glCanvas.height = h;
        lastVpW = 0;
        lastVpH = 0;
      }
      if (lastVpW !== w || lastVpH !== h) {
        gl.viewport(0, 0, w, h);
        lastVpW = w;
        lastVpH = h;
      }
    }

    function renderTablePlane(viewProj, source, bounds, planeZ, widthPx, heightPx, textureDirty) {
      if (!gl || !tableProgram || !tableVbo || !tableTex || !source || !bounds) return null;
      ensureGlSize(widthPx, heightPx);
      gl.disable(gl.DEPTH_TEST);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(tableProgram);
      gl.uniformMatrix4fv(tableLoc.uViewProj, false, viewProj);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tableTex);
      const sw = source.width || source.videoWidth || 0;
      const sh = source.height || source.videoHeight || 0;
      if (textureDirty || !tableTexUploaded || sw !== tableTexW || sh !== tableTexH) {
        if (tableTexUploaded && sw > 0 && sh > 0 && sw === tableTexW && sh === tableTexH) {
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);
        } else {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
          tableTexUploaded = true;
          tableTexW = sw;
          tableTexH = sh;
        }
      }
      gl.uniform1i(tableLoc.uTex, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, tableVbo);
      const qKey = bounds.xMin + "|" + bounds.xMax + "|" + bounds.yMin + "|" + bounds.yMax + "|" + planeZ;
      if (tableQuadKey !== qKey) {
        // 4 corners in TRIANGLE_STRIP order: TL (xMax, yMax), TR (xMax, yMin), BL (xMin, yMax), BR (xMin, yMin)
        tableQuadBuf[0]  = bounds.xMax; tableQuadBuf[1]  = bounds.yMax; tableQuadBuf[2]  = planeZ; tableQuadBuf[3]  = 0; tableQuadBuf[4]  = 0;
        tableQuadBuf[5]  = bounds.xMax; tableQuadBuf[6]  = bounds.yMin; tableQuadBuf[7]  = planeZ; tableQuadBuf[8]  = 1; tableQuadBuf[9]  = 0;
        tableQuadBuf[10] = bounds.xMin; tableQuadBuf[11] = bounds.yMax; tableQuadBuf[12] = planeZ; tableQuadBuf[13] = 0; tableQuadBuf[14] = 1;
        tableQuadBuf[15] = bounds.xMin; tableQuadBuf[16] = bounds.yMin; tableQuadBuf[17] = planeZ; tableQuadBuf[18] = 1; tableQuadBuf[19] = 1;
        gl.bufferData(gl.ARRAY_BUFFER, tableQuadBuf, gl.DYNAMIC_DRAW);
        tableQuadKey = qKey;
      }

      const tStride = 5 * 4;
      gl.enableVertexAttribArray(tableLoc.aPos);
      gl.vertexAttribPointer(tableLoc.aPos, 3, gl.FLOAT, false, tStride, 0);
      gl.enableVertexAttribArray(tableLoc.aUv);
      gl.vertexAttribPointer(tableLoc.aUv, 2, gl.FLOAT, false, tStride, 12);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.disableVertexAttribArray(tableLoc.aUv);
      gl.disableVertexAttribArray(tableLoc.aPos);
      gl.enable(gl.DEPTH_TEST);
      return glCanvas;
    }

    function render(viewProj, eyePos, q, widthPx, heightPx, alpha, renderOpts) {
      const wantArm = !renderOpts || renderOpts.drawArm !== false;
      const wantObjects = Boolean(renderOpts && renderOpts.drawObjects);
      const primary = getModel("b601");
      const canArm = Boolean(wantArm && gl && program && primary.manifest && primary.parts.length);
      const extraArms = Array.isArray(renderOpts && renderOpts.extraArms) ? renderOpts.extraArms : [];
      const readyExtras = (gl && program)
        ? extraArms.filter((e) => {
          if (!e || !e.kind) return false;
          const m = models[String(e.kind).toLowerCase()];
          return Boolean(m && m.manifest && m.parts.length);
        })
        : [];
      const canObj = Boolean(wantObjects && gl && objProgram && objVbo && objVertexCount > 0);
      if (!canArm && !readyExtras.length && !canObj) return null;

      ensureGlSize(widthPx, heightPx);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      if (canObj) {
        gl.useProgram(objProgram);
        gl.uniformMatrix4fv(objLoc.uViewProj, false, viewProj);
        gl.uniform3f(objLoc.uEye, eyePos[0], eyePos[1], eyePos[2]);
        gl.bindBuffer(gl.ARRAY_BUFFER, objVbo);
        const oStride = 9 * 4;
        gl.enableVertexAttribArray(objLoc.aPos);
        gl.vertexAttribPointer(objLoc.aPos, 3, gl.FLOAT, false, oStride, 0);
        gl.enableVertexAttribArray(objLoc.aNorm);
        gl.vertexAttribPointer(objLoc.aNorm, 3, gl.FLOAT, false, oStride, 12);
        gl.enableVertexAttribArray(objLoc.aCol);
        gl.vertexAttribPointer(objLoc.aCol, 3, gl.FLOAT, false, oStride, 24);
        gl.drawArrays(gl.TRIANGLES, 0, objVertexCount);
        gl.disableVertexAttribArray(objLoc.aCol);
        gl.disableVertexAttribArray(objLoc.aNorm);
        gl.disableVertexAttribArray(objLoc.aPos);
      }

      if (canArm || readyExtras.length) {
        gl.useProgram(program);
        gl.uniformMatrix4fv(loc.uViewProj, false, viewProj);
        gl.uniform3f(loc.uEye, eyePos[0], eyePos[1], eyePos[2]);
        gl.enableVertexAttribArray(loc.aPos);
        gl.enableVertexAttribArray(loc.aNorm);
        if (canArm) {
          drawModelParts(primary, q, alpha, null);
        }
        for (let i = 0; i < readyExtras.length; i += 1) {
          const entry = readyExtras[i];
          const m = models[String(entry.kind).toLowerCase()];
          drawModelParts(m, entry.q, entry.alpha, entry.basePose);
        }
        gl.disableVertexAttribArray(loc.aNorm);
        gl.disableVertexAttribArray(loc.aPos);
      }
      return glCanvas;
    }

    function hasArmGL() {
      return Boolean(gl && program && !(gl.isContextLost && gl.isContextLost()));
    }

    return {
      load: load,
      loadArm: loadArm,
      render: render,
      renderTablePlane: renderTablePlane,
      setObjectMeshes: setObjectMeshes,
      getStatus: () => statusObj("b601"),
      getArmStatus: (kind) => statusObj(kind),
      isArmReady: (kind) => {
        if (!hasArmGL()) return false;
        const m = models[String(kind || "b601").toLowerCase()];
        return Boolean(m && m.parts.length > 0);
      },
      get hasWebGL() { return Boolean(gl && objProgram && !(gl.isContextLost && gl.isContextLost())); },
      get hasTableGL() { return Boolean(gl && tableProgram && tableVbo && tableTex && !(gl.isContextLost && gl.isContextLost())); },
      get hasObjectMesh() { return objVertexCount > 0; },
      get ready() { return hasArmGL() && getModel("b601").parts.length > 0; },
      get manifest() { return getModel("b601").manifest; },
    };
  }

  const exported = {
    create: create,
    parseBinaryStl: parseBinaryStl,
    buildVoxelMeshGeometry: buildVoxelMeshGeometry,
    computeLinkTransforms: computeLinkTransforms,
    makeOrbitViewProj: makeOrbitViewProj,
    makeTopDownViewProj: makeTopDownViewProj,
    gripperSlideFromQ: gripperSlideFromQ,
  };
  if (typeof window !== "undefined") window.CadRenderer = exported;
  if (typeof module !== "undefined" && module.exports) module.exports = exported;
})();
