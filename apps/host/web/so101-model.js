/* Pure-JS SO-101 kinematics, base-pose transforms, IK, and reach envelope.
 *
 * Transcribed directly from `apps/host/lib/so101_ik.py` (SO101_Arm.urdf)
 * so the browser UI, agent reach checks, and 3D fused workbench view agree
 * with the host planner without extra server round-trips.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.So101Model = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";

  const DEFAULT_BASE_POSE = [0.55, 0.0, 0.0, 0.0, 0.0, Math.PI];

  // Stock SO-101 URDF joint transforms: { name, xyz, rpy, limits }
  const JOINTS = [
    { name: "shoulder_pan",  xyz: [0.0388353, -8.97657e-09, 0.0624],  rpy: [3.14159, 4.18253e-17, -3.14159], limits: [-1.91986, 1.91986] },
    { name: "shoulder_lift", xyz: [-0.0303992, -0.0182778, -0.0542],  rpy: [-1.5708, -1.5708, 0.0],          limits: [-1.74533, 1.74533] },
    { name: "elbow_flex",    xyz: [-0.11257, -0.028, 1.73763e-16],    rpy: [-3.63608e-16, 8.74301e-16, 1.5708], limits: [-1.69, 1.69] },
    { name: "wrist_flex",    xyz: [-0.1349, 0.0052, 3.62355e-17],     rpy: [4.02456e-15, 8.67362e-16, -1.5708], limits: [-1.65806, 1.65806] },
    { name: "wrist_roll",    xyz: [5.55112e-17, -0.0611, 0.0181],     rpy: [1.5708, 0.0486795, 3.14159],     limits: [-2.74385, 2.84121] },
  ];

  const TOOL_XYZ = [-0.0079, -0.000218121, -0.0981274];
  const TOOL_RPY = [0.0, 3.14159, 0.0];
  const MAX_REACH_M = 0.39;

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function rotX(a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [[1, 0, 0], [0, c, -s], [0, s, c]];
  }
  function rotY(a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
  }
  function rotZ(a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
  }

  function mul3(A, B) {
    const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < 3; i += 1) {
      for (let j = 0; j < 3; j += 1) {
        C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
      }
    }
    return C;
  }

  function matVec3(R, v) {
    return [
      R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
      R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
      R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
    ];
  }

  function matTVec3(R, v) {
    return [
      R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2],
      R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2],
      R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2],
    ];
  }

  function rpyToRot(rpy) {
    return mul3(mul3(rotZ(rpy[2]), rotY(rpy[1])), rotX(rpy[0]));
  }

  function makeTransform(xyz, rpy) {
    return { R: rpyToRot(rpy), t: [xyz[0], xyz[1], xyz[2]] };
  }

  function mulT(A, B) {
    const t = matVec3(A.R, B.t);
    return {
      R: mul3(A.R, B.R),
      t: [A.t[0] + t[0], A.t[1] + t[1], A.t[2] + t[2]],
    };
  }

  function parseBasePose(basePose) {
    if (!Array.isArray(basePose) || basePose.length !== 6) {
      return DEFAULT_BASE_POSE.slice();
    }
    return basePose.map((v) => (Number.isFinite(Number(v)) ? Number(v) : 0));
  }

  function basePoseTransform(basePose) {
    const bp = parseBasePose(basePose);
    return makeTransform([bp[0], bp[1], bp[2]], [bp[3], bp[4], bp[5]]);
  }

  function transformWorldToArm(pointWorld, basePose) {
    const T = basePoseTransform(basePose);
    const diff = [
      Number(pointWorld[0]) - T.t[0],
      Number(pointWorld[1]) - T.t[1],
      Number(pointWorld[2]) - T.t[2],
    ];
    return matTVec3(T.R, diff);
  }

  function transformArmToWorld(pointArm, basePose) {
    const T = basePoseTransform(basePose);
    const rot = matVec3(T.R, [Number(pointArm[0]), Number(pointArm[1]), Number(pointArm[2])]);
    return [rot[0] + T.t[0], rot[1] + T.t[1], rot[2] + T.t[2]];
  }

  const FIXED_T = JOINTS.map((j) => makeTransform(j.xyz, j.rpy));
  const TOOL_T = makeTransform(TOOL_XYZ, TOOL_RPY);

  function forward(q5, withFrames) {
    let T = { R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0, 0] };
    const links = withFrames ? null : [[0, 0, 0]];
    const axes = withFrames ? new Array(5) : null;
    const origins = withFrames ? new Array(5) : null;
    for (let i = 0; i < 5; i += 1) {
      T = mulT(T, FIXED_T[i]);
      if (withFrames) {
        origins[i] = T.t;
        axes[i] = [T.R[0][2], T.R[1][2], T.R[2][2]];
      }
      const angle = Number((q5 && q5[i]) || 0);
      T = { R: mul3(T.R, rotZ(angle)), t: T.t };
      if (links) links.push(T.t.slice());
    }
    const Ttool = mulT(T, TOOL_T);
    if (links) links.push(Ttool.t.slice());
    return withFrames ? { tool: Ttool, origins: origins, axes: axes } : { tool: Ttool, links: links };
  }

  function forwardWorld(q5, basePose) {
    const res = forward(q5);
    const Tbase = basePoseTransform(basePose);
    const R = Tbase.R;
    const bt = Tbase.t;
    return {
      tool: mulT(Tbase, res.tool),
      links: res.links.map((pt) => [
        R[0][0] * pt[0] + R[0][1] * pt[1] + R[0][2] * pt[2] + bt[0],
        R[1][0] * pt[0] + R[1][1] * pt[1] + R[1][2] * pt[2] + bt[1],
        R[2][0] * pt[0] + R[2][1] * pt[1] + R[2][2] * pt[2] + bt[2],
      ]),
    };
  }

  function solve3x3(A, b) {
    const M = [
      [A[0][0], A[0][1], A[0][2], b[0]],
      [A[1][0], A[1][1], A[1][2], b[1]],
      [A[2][0], A[2][1], A[2][2], b[2]],
    ];
    for (let col = 0; col < 3; col += 1) {
      let piv = col;
      for (let row = col + 1; row < 3; row += 1) {
        if (Math.abs(M[row][col]) > Math.abs(M[piv][col])) piv = row;
      }
      if (Math.abs(M[piv][col]) < 1e-12) return null;
      if (piv !== col) {
        const tmp = M[col];
        M[col] = M[piv];
        M[piv] = tmp;
      }
      const scale = M[col][col];
      for (let j = col; j < 4; j += 1) M[col][j] /= scale;
      for (let row = 0; row < 3; row += 1) {
        if (row === col) continue;
        const f = M[row][col];
        for (let j = col; j < 4; j += 1) M[row][j] -= f * M[col][j];
      }
    }
    return [M[0][3], M[1][3], M[2][3]];
  }

  function solveIk(targetLocal, options) {
    const opts = options || {};
    const posTol = Number(opts.posTol || 0.006);
    const maxIters = Number(opts.maxIters || 45);
    const damping = Number(opts.damping || 0.03);
    const tx = Number(targetLocal[0]);
    const ty = Number(targetLocal[1]);
    const tz = Number(targetLocal[2]);
    const pan = clamp(Math.hypot(tx, ty) > 1e-6 ? -Math.atan2(ty, tx) : 0, JOINTS[0].limits[0], JOINTS[0].limits[1]);
    const seeds = [];
    if (Array.isArray(opts.seed) && opts.seed.length >= 5) {
      seeds.push(opts.seed.slice(0, 5));
    }
    seeds.push(
      [pan, -0.3, 0.6, 0.8, 0.0],
      [pan, 0.3, -0.4, 0.6, 0.0],
      [pan, -0.8, 1.0, 0.5, 0.0]
    );
    let bestQ = seeds[0].slice();
    let bestErr = Infinity;

    for (let s = 0; s < seeds.length; s += 1) {
      const q = seeds[s].slice();
      for (let iter = 0; iter < maxIters; iter += 1) {
        const fk = forward(q, true);
        const p0 = fk.tool.t;
        const ex = tx - p0[0], ey = ty - p0[1], ez = tz - p0[2];
        const err = Math.hypot(ex, ey, ez);
        if (err < bestErr) {
          bestErr = err;
          bestQ = q.slice();
        }
        if (err <= posTol) {
          return { q: bestQ, err: bestErr, ok: true };
        }
        // Geometric linear Jacobian: J_j = axis_j x (p_tool - origin_j)
        const J0 = [0, 0, 0, 0, 0];
        const J1 = [0, 0, 0, 0, 0];
        const J2 = [0, 0, 0, 0, 0];
        for (let j = 0; j < 5; j += 1) {
          const ax = fk.axes[j];
          const org = fk.origins[j];
          const dx = p0[0] - org[0];
          const dy = p0[1] - org[1];
          const dz = p0[2] - org[2];
          J0[j] = ax[1] * dz - ax[2] * dy;
          J1[j] = ax[2] * dx - ax[0] * dz;
          J2[j] = ax[0] * dy - ax[1] * dx;
        }
        const J = [J0, J1, J2];
        const d2 = damping * damping;
        const JJt = [[d2, 0, 0], [0, d2, 0], [0, 0, d2]];
        for (let r = 0; r < 3; r += 1) {
          for (let c = 0; c < 3; c += 1) {
            let sum = 0;
            for (let j = 0; j < 5; j += 1) sum += J[r][j] * J[c][j];
            JJt[r][c] += sum;
          }
        }
        const y = solve3x3(JJt, [ex, ey, ez]);
        if (!y) break;
        const dq = [0, 0, 0, 0, 0];
        let norm = 0;
        for (let j = 0; j < 5; j += 1) {
          dq[j] = J0[j] * y[0] + J1[j] * y[1] + J2[j] * y[2];
          norm += dq[j] * dq[j];
        }
        norm = Math.sqrt(norm);
        const cap = norm > 0.25 ? (0.25 / norm) : 1.0;
        for (let j = 0; j < 5; j += 1) {
          q[j] = clamp(q[j] + dq[j] * cap, JOINTS[j].limits[0], JOINTS[j].limits[1]);
        }
      }
    }
    return { q: bestQ, err: bestErr, ok: bestErr <= posTol };
  }

  function checkWorldPoint(pointWorld, basePose) {
    const local = transformWorldToArm(pointWorld, basePose);
    const dist = Math.hypot(local[0], local[1]);
    const totalDist = Math.hypot(local[0], local[1], local[2]);
    if (totalDist > MAX_REACH_M + 0.04 || local[2] < -0.02) {
      return {
        reachable: false,
        inside_band: false,
        dist_m: dist,
        local_m: local,
        ik_err_m: null,
      };
    }
    const ik = solveIk(local, { posTol: 0.008, maxIters: 35 });
    return {
      reachable: ik.ok,
      inside_band: ik.ok,
      dist_m: dist,
      local_m: local,
      ik_err_m: ik.err,
    };
  }

  const reachBandCache = new Map();
  function computeReachBand(tipHeightWorld, basePose) {
    const bp = parseBasePose(basePose);
    const key = Number(tipHeightWorld).toFixed(4) + "|"
      + bp.map((v) => v.toFixed(4)).join(",");
    if (reachBandCache.has(key)) {
      const hit = reachBandCache.get(key);
      reachBandCache.delete(key);
      reachBandCache.set(key, hit);
      return hit;
    }
    const localZ = Number(tipHeightWorld) - bp[2];
    let inner = null;
    let outer = null;
    let warmSeed = null;
    // Scan along arm +X radial axis in 1.5 cm increments, warm-starting from previous valid q.
    for (let r = 0.06; r <= MAX_REACH_M; r += 0.015) {
      const ik = solveIk([r, 0, localZ], { posTol: 0.008, maxIters: 30, seed: warmSeed });
      if (ik.ok) {
        warmSeed = ik.q;
        if (inner === null) inner = r;
        outer = r;
      } else if (outer !== null) {
        break;
      }
    }
    const result = (inner === null || outer === null || outer <= inner) ? null : {
      inner: inner,
      outer: outer,
      tipHeight: Number(tipHeightWorld),
      localZ: localZ,
      basePose: bp,
      // Shoulder pan limit is ±1.92 rad (~±110 deg) around arm +X.
      sector: [JOINTS[0].limits[0], JOINTS[0].limits[1]],
    };
    if (reachBandCache.size >= 16) reachBandCache.delete(reachBandCache.keys().next().value);
    reachBandCache.set(key, result);
    return result;
  }

  function sampleReachArc(band, radius, steps) {
    if (!band || !(radius > 0)) return [];
    const n = Math.max(8, Number(steps) || 72);
    const cacheKey = Number(radius).toFixed(5) + ":" + n;
    if (band._arcCache && band._arcCache[cacheKey]) return band._arcCache[cacheKey];
    const [a0, a1] = band.sector;
    const { R, t } = basePoseTransform(band.basePose);
    const lz = band.localZ;
    const pts = new Array(n + 1);
    for (let i = 0; i <= n; i += 1) {
      const a = a0 + (a1 - a0) * (i / n);
      const lx = radius * Math.cos(a);
      const ly = radius * Math.sin(a);
      pts[i] = [
        R[0][0] * lx + R[0][1] * ly + R[0][2] * lz + t[0],
        R[1][0] * lx + R[1][1] * ly + R[1][2] * lz + t[1],
        R[2][0] * lx + R[2][1] * ly + R[2][2] * lz + t[2],
      ];
    }
    if (!band._arcCache) band._arcCache = Object.create(null);
    band._arcCache[cacheKey] = pts;
    return pts;
  }

  return {
    DEFAULT_BASE_POSE: DEFAULT_BASE_POSE,
    JOINTS: JOINTS,
    MAX_REACH_M: MAX_REACH_M,
    parseBasePose: parseBasePose,
    basePoseTransform: basePoseTransform,
    transformWorldToArm: transformWorldToArm,
    transformArmToWorld: transformArmToWorld,
    forward: forward,
    forwardWorld: forwardWorld,
    solveIk: solveIk,
    checkWorldPoint: checkWorldPoint,
    computeReachBand: computeReachBand,
    sampleReachArc: sampleReachArc,
  };
});
