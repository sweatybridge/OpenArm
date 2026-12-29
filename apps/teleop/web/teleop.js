/**
 * Browser Web Serial (Feetech STS3215) + WebRTC DataChannel teleoperation client
 * for an SO-101 leader arm controlling either an SO-101 or B601-RS follower.
 *
 * Exposes `window.RebotTeleop` (and `module.exports` in Node for unit tests).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.RebotTeleop = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const STS_HEADER = 0xff;
  const STS_BROADCAST_ID = 0xfe;
  const INST_READ = 0x02;
  const INST_WRITE = 0x03;
  const INST_SYNC_READ = 0x82;
  const ADDR_MIN_POSITION_LIMIT = 9; // 4 bytes: min_position_limit (u16 LE) + max_position_limit (u16 LE)
  const ADDR_HOMING_OFFSET = 31; // 2 bytes: sign-magnitude u16 LE (bit 11 = sign, bits 0..10 = magnitude)
  const ADDR_TORQUE_ENABLE = 40;
  const ADDR_PRESENT_POSITION = 56;
  const STS_RESOLUTION = 4096;
  const STS_MIDPOINT = 2047;
  const MIN_CALIBRATED_SPAN = 100; // matches so101-edge MIN_SWEEP_STEPS
  const FULL_TURN_IDS = new Set([5]); // wrist_roll: LeRobot calibrates full-turn with 0..4095 limits + non-zero Homing_Offset
  const DEFAULT_IDS = [1, 2, 3, 4, 5, 6];
  const JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
  ];
  const RAD_PER_TICK = (2 * Math.PI) / STS_RESOLUTION;

  // Common USB-to-TTL chips used on Waveshare / Seeed SO-101 servo driver boards.
  const SERIAL_FILTERS = [
    { usbVendorId: 0x1a86 }, // WCH CH340 / CH343
    { usbVendorId: 0x10c4 }, // Silicon Labs CP2102
    { usbVendorId: 0x0403 }, // FTDI
  ];

  function feetechChecksum(bytes) {
    let sum = 0;
    for (let i = 2; i < bytes.length; i += 1) {
      sum += bytes[i];
    }
    return (~sum) & 0xff;
  }

  function buildPacket(id, instruction, params) {
    const length = params.length + 2;
    const pkt = new Uint8Array(params.length + 6);
    pkt[0] = STS_HEADER;
    pkt[1] = STS_HEADER;
    pkt[2] = id & 0xff;
    pkt[3] = length & 0xff;
    pkt[4] = instruction & 0xff;
    for (let i = 0; i < params.length; i += 1) {
      pkt[5 + i] = params[i] & 0xff;
    }
    pkt[pkt.length - 1] = feetechChecksum(pkt.subarray(0, pkt.length - 1));
    return pkt;
  }

  function buildWritePacket(id, addr, values) {
    return buildPacket(id, INST_WRITE, [addr, ...values]);
  }

  function buildReadPacket(id, addr, count) {
    return buildPacket(id, INST_READ, [addr, count]);
  }

  function buildSyncReadPacket(addr, count, ids) {
    return buildPacket(STS_BROADCAST_ID, INST_SYNC_READ, [addr, count, ...ids]);
  }

  /**
   * Parse complete Feetech status packets from a byte buffer.
   * Returns `{ packets: [{ id, error, params }], remaining: Uint8Array }`.
   */
  function parseStatusPackets(buffer) {
    const packets = [];
    let i = 0;
    while (i + 5 < buffer.length) {
      if (buffer[i] !== STS_HEADER || buffer[i + 1] !== STS_HEADER) {
        i += 1;
        continue;
      }
      const id = buffer[i + 2];
      const len = buffer[i + 3];
      if (len < 2) {
        i += 2;
        continue;
      }
      const total = len + 4;
      if (i + total > buffer.length) {
        break; // wait for more bytes
      }
      const frame = buffer.subarray(i, i + total);
      const expected = feetechChecksum(frame.subarray(0, total - 1));
      if (frame[total - 1] === expected) {
        packets.push({
          id,
          error: frame[4],
          params: frame.slice(5, total - 1),
        });
        i += total;
      } else {
        i += 1; // resync on bad checksum
      }
    }
    return { packets, remaining: i >= buffer.length ? EMPTY_U8 : buffer.slice(i) };
  }

  const EMPTY_U8 = new Uint8Array(0);
  const round5 = (v) => Math.round(v * 1e5) / 1e5;

  /**
   * Convert 6 raw 12-bit STS3215 encoder ticks (`[0..4095]`) to SO-101 joint radians.
   * Arm joints (IDs 1..5) assume EEPROM homing_offset centers neutral pose at 2047;
   * gripper (ID 6) maps calibrated `[range_min, range_max]` to `[0.0, 1.5]` rad.
   */
  function ticksToRadians(ticksById, calibration) {
    let gCal = null;
    if (calibration && typeof calibration === "object") {
      if (calibration.gripper && calibration.gripper.id === 6) {
        gCal = calibration.gripper;
      } else {
        for (const k in calibration) {
          const entry = calibration[k];
          if (entry && entry.id === 6) {
            gCal = entry;
            break;
          }
        }
      }
    }
    const q = new Array(6);
    for (let idx = 0; idx < 5; idx += 1) {
      const id = idx + 1;
      const raw = Number(ticksById[id] ?? STS_MIDPOINT);
      q[idx] = round5((raw - STS_MIDPOINT) * RAD_PER_TICK);
    }
    const gripRaw = Number(ticksById[6] ?? STS_MIDPOINT);
    if (gCal && typeof gCal.range_min === "number" && typeof gCal.range_max === "number" && gCal.range_max > gCal.range_min) {
      const frac = Math.max(0, Math.min(1, (gripRaw - gCal.range_min) / (gCal.range_max - gCal.range_min)));
      q[5] = round5(frac * 1.5);
    } else {
      const rad = (gripRaw - STS_MIDPOINT) * RAD_PER_TICK;
      q[5] = round5(Math.max(0, Math.min(1.5, rad)));
    }
    return q;
  }

  const MAX_CONSECUTIVE_READ_ERRORS = 10;

  class WebSerialFeetechBus {
    constructor(port, { baudRate = 1000000, ids = DEFAULT_IDS } = {}) {
      this.port = port;
      this.baudRate = baudRate;
      this.ids = ids.slice();
      this._validIds = new Set(this.ids);
      this._posSyncPacket = buildSyncReadPacket(ADDR_PRESENT_POSITION, 2, this.ids);
      this.calibration = null;
      this._writer = null;
      this._reader = null;
      this._pendingRead = null;
      this._rxBuf = EMPTY_U8;
      this._closed = false;
      this._onDisconnect = null;
      this._disconnectHandler = null;
    }

    static isSupported() {
      return typeof navigator !== "undefined" && Boolean(navigator.serial);
    }

    static async requestAndOpen(opts = {}) {
      if (!WebSerialFeetechBus.isSupported()) {
        throw new Error("Web Serial is not supported in this browser (use Chrome or Edge over HTTPS/localhost)");
      }
      let port;
      try {
        port = await navigator.serial.requestPort({ filters: SERIAL_FILTERS });
      } catch (err) {
        if (err && err.name === "NotFoundError") {
          throw err;
        }
        port = await navigator.serial.requestPort();
      }
      const bus = new WebSerialFeetechBus(port, opts);
      await bus.open();
      return bus;
    }

    setDisconnectListener(fn) {
      this._onDisconnect = typeof fn === "function" ? fn : null;
    }

    async open() {
      await this.port.open({ baudRate: this.baudRate });
      this._writer = this.port.writable.getWriter();
      this._reader = this.port.readable.getReader();
      this._pendingRead = null;
      if (typeof this.port.addEventListener === "function") {
        this._disconnectHandler = () => {
          this._closed = true;
          if (this._onDisconnect) this._onDisconnect();
        };
        this.port.addEventListener("disconnect", this._disconnectHandler);
      }
      try {
        await this.disableTorque();
        this.calibration = await this.readCalibrationFromEeprom();
      } catch (err) {
        await this.close();
        throw err;
      }
    }

    async close() {
      this._closed = true;
      if (this._disconnectHandler && typeof this.port.removeEventListener === "function") {
        try {
          this.port.removeEventListener("disconnect", this._disconnectHandler);
        } catch {
          // ignore
        }
      }
      this._disconnectHandler = null;
      this._onDisconnect = null;
      if (this._reader) {
        try {
          await this._reader.cancel();
        } catch {
          // ignore close race
        }
        try {
          this._reader.releaseLock();
        } catch {
          // ignore release race
        }
      }
      try {
        if (this._writer) {
          this._writer.releaseLock();
        }
      } catch {
        // ignore close race
      }
      try {
        await this.port.close();
      } catch {
        // ignore already-closed port
      }
      this._reader = null;
      this._writer = null;
      this._pendingRead = null;
      this._rxBuf = new Uint8Array(0);
    }

    async _write(bytes) {
      if (!this._writer || this._closed) throw new Error("serial port is not open");
      await this._writer.write(bytes);
    }

    async _nextChunk(timeoutMs) {
      if (!this._reader || this._closed) return { done: true };
      // Reuse a single in-flight reader.read() across timeouts so timed-out
      // reads never orphan promises and silently swallow subsequent servo bytes.
      if (!this._pendingRead) {
        const readPromise = this._reader.read().then(
          (res) => {
            this._pendingRead = null;
            return res;
          },
          (err) => {
            this._pendingRead = null;
            throw err;
          }
        );
        // Prevent unhandled rejection if timeout wins the race and port unplugs later.
        readPromise.catch(() => {});
        this._pendingRead = readPromise;
      }
      let timerId;
      const timerPromise = new Promise((resolve) => {
        timerId = setTimeout(() => resolve({ timeout: true }), timeoutMs);
      });
      try {
        return await Promise.race([this._pendingRead, timerPromise]);
      } finally {
        clearTimeout(timerId);
      }
    }

    async _readPackets(expectedCount, timeoutMs) {
      const deadline = performance.now() + timeoutMs;
      const collected = [];
      while (collected.length < expectedCount && !this._closed) {
        const rem = deadline - performance.now();
        if (rem <= 0) break;
        const res = await this._nextChunk(rem);
        if (res.timeout || res.done) break;
        if (res.value && res.value.length) {
          const merged = new Uint8Array(this._rxBuf.length + res.value.length);
          merged.set(this._rxBuf, 0);
          merged.set(res.value, this._rxBuf.length);
          const parsed = parseStatusPackets(merged);
          this._rxBuf = parsed.remaining;
          for (const pkt of parsed.packets) {
            collected.push(pkt);
          }
        }
      }
      return collected;
    }

    async _syncReadWithFallback(addr, count, syncTimeoutMs, singleTimeoutMs) {
      const byId = {};
      const validIds = this._validIds;
      const ingest = (packets) => {
        for (const pkt of packets) {
          if (validIds.has(pkt.id) && pkt.error === 0 && pkt.params.length >= count) {
            byId[pkt.id] = pkt.params;
          }
        }
      };
      const syncPkt = (addr === ADDR_PRESENT_POSITION && count === 2)
        ? this._posSyncPacket
        : buildSyncReadPacket(addr, count, this.ids);
      await this._write(syncPkt);
      ingest(await this._readPackets(this.ids.length, syncTimeoutMs));
      for (const id of this.ids) {
        if (byId[id] !== undefined) continue;
        await this._write(buildReadPacket(id, addr, count));
        ingest(await this._readPackets(1, singleTimeoutMs));
      }
      return byId;
    }

    async disableTorque() {
      for (const id of this.ids) {
        await this._write(buildWritePacket(id, ADDR_TORQUE_ENABLE, [0]));
      }
      // Drain status replies so the read buffer starts clean.
      await this._readPackets(this.ids.length, 40);
      this._rxBuf = new Uint8Array(0);
    }

    /**
     * Read and verify calibrated `[min_position_limit, max_position_limit]` from
     * every leader servo's STS3215 EEPROM (addrs 9..12). Rejects uncalibrated arms
     * (missing reply, hardware error flag, factory-default `0..4095`, invalid bounds,
     * or span < 100 ticks) so warped leader kinematics can never drive a follower arm.
     */
    async readCalibrationFromEeprom() {
      const paramsById = await this._syncReadWithFallback(ADDR_MIN_POSITION_LIMIT, 4, 30, 20);
      const missing = this.ids.filter((id) => paramsById[id] === undefined);
      if (missing.length > 0) {
        throw new Error(`missing EEPROM calibration reply from leader servo ID(s): ${missing.join(", ")}`);
      }

      const uncalibrated = [];
      const cal = {};
      for (let i = 0; i < this.ids.length; i += 1) {
        const id = this.ids[i];
        const p = paramsById[id];
        const rMin = p[0] | (p[1] << 8);
        const rMax = p[2] | (p[3] << 8);
        const isFullRange = rMin === 0 && rMax === STS_RESOLUTION - 1;
        let ok =
          rMin >= 0 &&
          rMax < STS_RESOLUTION &&
          rMax > rMin &&
          (rMax - rMin) >= MIN_CALIBRATED_SPAN &&
          !isFullRange;
        if (!ok && isFullRange && FULL_TURN_IDS.has(id)) {
          await this._write(buildReadPacket(id, ADDR_HOMING_OFFSET, 2));
          const replies = await this._readPackets(1, 30);
          const reply = replies.find((pkt) => pkt.id === id && pkt.error === 0 && pkt.params && pkt.params.length === 2);
          if (reply) {
            const rawOffset = reply.params[0] | (reply.params[1] << 8);
            ok = (rawOffset & 0x07ff) !== 0;
          }
        }
        if (!ok) {
          uncalibrated.push(id);
          continue;
        }
        const name = (id >= 1 && id <= JOINT_NAMES.length) ? JOINT_NAMES[id - 1] : `motor_${id}`;
        cal[name] = { id, range_min: rMin, range_max: rMax };
      }

      if (uncalibrated.length > 0) {
        throw new Error(
          `leader arm is uncalibrated on servo ID(s): ${uncalibrated.join(", ")} — run 'so101-edge calibrate' or LeRobot calibration first`
        );
      }
      return cal;
    }

    async readTicks() {
      const paramsById = await this._syncReadWithFallback(ADDR_PRESENT_POSITION, 2, 16, 10);
      const ticks = {};
      for (const id of this.ids) {
        const p = paramsById[id];
        if (!p) continue;
        const raw = p[0] | (p[1] << 8);
        if (raw >= 0 && raw < STS_RESOLUTION) {
          ticks[id] = raw;
        }
      }
      return ticks;
    }

    async readRadians() {
      const ticks = await this.readTicks();
      const missing = this.ids.filter((id) => ticks[id] === undefined);
      if (missing.length > 0) {
        throw new Error(`missing encoder reply from servo IDs: ${missing.join(", ")}`);
      }
      return ticksToRadians(ticks, this.calibration);
    }
  }

  function timeoutSignal(ms) {
    return typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function"
      ? AbortSignal.timeout(ms)
      : undefined;
  }

  async function fetchIceServers(token = "") {
    const fallback = [{ urls: ["stun:stun.l.google.com:19302"] }];
    if (typeof fetch !== "function") return fallback;
    try {
      const headers = {};
      if (token) headers["X-Rebot-Token"] = token;
      const resp = await fetch("/teleop/ice", { headers, signal: timeoutSignal(3000) });
      if (!resp.ok) return fallback;
      const doc = await resp.json();
      if (doc && Array.isArray(doc.ice_servers) && doc.ice_servers.length > 0) {
        return doc.ice_servers;
      }
    } catch {
      // fall back to default public STUN
    }
    return fallback;
  }

  /**
   * Connect a browser WebRTC Peer to the standalone teleop server.
   * Multiple clients can connect simultaneously to watch the shared live camera
   * stream, then claim exclusive robot control via `peer.claimControl({ arm })`.
   */
  async function connectWebRTCTeleop({
    token = "",
    iceServers = null,
    videoCanvas = null,
    videoSource = "",
    onVideoFrame = null,
    onVideoError = null,
    onTelemetry = () => {},
    onControlStatus = () => {},
    onClose = () => {},
  } = {}) {
    const resolvedIce = Array.isArray(iceServers) && iceServers.length > 0
      ? iceServers
      : await fetchIceServers(token);
    const pc = new RTCPeerConnection({ iceServers: resolvedIce });
    const channel = pc.createDataChannel("teleop", {
      ordered: false,
      maxRetransmits: 0,
    });

    const wcApi = typeof globalThis !== "undefined"
      ? globalThis.RebotWebCodecsPlayer
      : (typeof window !== "undefined" ? window.RebotWebCodecsPlayer : null);
    let videoPlayer = null;
    let videoChannel = null;
    if (videoCanvas && wcApi && wcApi.isSupported()) {
      videoPlayer = new wcApi.WebCodecsCanvasPlayer(videoCanvas, {
        onFrame: onVideoFrame,
        onError: onVideoError,
      });
      videoChannel = pc.createDataChannel("video", {
        ordered: false,
        maxRetransmits: 0,
      });
      videoChannel.binaryType = "arraybuffer";
      videoChannel.onmessage = (ev) => {
        if (videoPlayer && ev.data instanceof ArrayBuffer) {
          videoPlayer.feedPacket(new Uint8Array(ev.data));
        }
      };
    }

    const closeVideo = () => {
      if (videoChannel) {
        videoChannel.onmessage = null;
      }
      if (videoPlayer) {
        const vp = videoPlayer;
        videoPlayer = null;
        try {
          vp.close();
        } catch {
          // ignore close error
        }
      }
    };

    let closed = false;
    const fireClose = () => {
      if (closed) return;
      closed = true;
      channel.onmessage = null;
      channel.onclose = null;
      pc.onconnectionstatechange = null;
      closeVideo();
      onClose();
    };

    channel.onmessage = (ev) => {
      if (closed) return;
      try {
        const msg = JSON.parse(ev.data);
        if (msg && msg.type === "control_status") {
          onControlStatus(msg);
        } else {
          onTelemetry(msg);
        }
      } catch {
        // ignore malformed telemetry
      }
    };
    channel.onclose = fireClose;

    try {
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);

      if (pc.iceGatheringState !== "complete") {
        await new Promise((resolve) => {
          const ac = new AbortController();
          const done = () => {
            clearTimeout(timer);
            ac.abort();
            resolve();
          };
          const timer = setTimeout(done, 3000);
          pc.addEventListener("icegatheringstatechange", () => {
            if (pc.iceGatheringState === "complete") done();
          }, { signal: ac.signal });
        });
      }

      const headers = { "Content-Type": "application/json" };
      if (token) headers["X-Rebot-Token"] = token;
      const resp = await fetch("/teleop/webrtc/offer", {
        method: "POST",
        headers,
        signal: timeoutSignal(10000),
        body: JSON.stringify({
          sdp: pc.localDescription.sdp,
          type: pc.localDescription.type,
          video_source: videoSource,
        }),
      });
      const answer = await resp.json().catch(() => ({}));
      if (!resp.ok || !answer.ok) {
        throw new Error(answer.error || `teleop offer failed (${resp.status})`);
      }

      await pc.setRemoteDescription({ sdp: answer.sdp, type: answer.type });
      if (channel.readyState !== "open") {
        await new Promise((resolve, reject) => {
          const ac = new AbortController();
          const settle = (fn, arg) => {
            clearTimeout(timer);
            ac.abort();
            fn(arg);
          };
          const timer = setTimeout(() => settle(reject, new Error("DataChannel open timeout")), 10000);
          channel.addEventListener("open", () => settle(resolve), { signal: ac.signal });
          channel.addEventListener("error", () => settle(reject, new Error("DataChannel error")), { signal: ac.signal });
          pc.addEventListener("connectionstatechange", () => {
            if (pc.connectionState === "failed" || pc.connectionState === "closed") {
              settle(reject, new Error(`WebRTC connection ${pc.connectionState}`));
            }
          }, { signal: ac.signal });
        });
      }
      pc.onconnectionstatechange = () => {
        if (["failed", "closed", "disconnected"].includes(pc.connectionState)) {
          fireClose();
        }
      };

      const peerId = answer.peer_id || "";
      let seq = 0;

      const authHeaders = () => {
        const h = { "Content-Type": "application/json" };
        if (token) h["X-Rebot-Token"] = token;
        return h;
      };

      return {
        transport: "webrtc",
        peerId,
        video: answer.video || null,
        active: Boolean(answer.active),
        activeArm: answer.active_arm || null,
        ownerPeerId: answer.owner_peer_id || null,
        isOpen() {
          return !closed && channel.readyState === "open";
        },
        async claimControl({ arm = "b601", hz = 50, watchdogMs = 250, posScale = 1.2 } = {}) {
          const r = await fetch("/teleop/start", {
            method: "POST",
            headers: authHeaders(),
            signal: timeoutSignal(10000),
            body: JSON.stringify({
              peer_id: peerId,
              arm,
              hz,
              watchdog_ms: watchdogMs,
              pos_scale: posScale,
            }),
          });
          const doc = await r.json().catch(() => ({}));
          if (!r.ok || !doc.ok) {
            const err = new Error(doc.error || `failed to claim control (${r.status})`);
            if (doc.edge_ok === false || (doc.edge_errors && Object.keys(doc.edge_errors).length > 0)) {
              err.estopFailed = true;
              err.estopError = err.message;
            }
            throw err;
          }
          return {
            sessionId: doc.session_id,
            arm: doc.arm,
            armKind: doc.arm_kind,
            mode: doc.mode,
            initialQ: doc.initial_q,
          };
        },
        async releaseControl({ sessionId = "", emergency = false } = {}) {
          if (emergency && channel.readyState === "open") {
            try {
              channel.send(JSON.stringify({ type: "stop", emergency: true }));
            } catch {
              // ignore UDP send failure; HTTP stop below is reliable
            }
          }
          const payload = emergency
            ? { emergency: true }
            : { peer_id: peerId, ...(sessionId ? { session_id: sessionId } : {}) };
          try {
            const resp = await fetch("/teleop/stop", {
              method: "POST",
              headers: authHeaders(),
              body: JSON.stringify(payload),
              keepalive: true,
            });
            let doc = null;
            try {
              doc = await resp.json();
            } catch {
              doc = null;
            }
            const edgeErrors =
              doc && doc.edge_errors && Object.keys(doc.edge_errors).length > 0
                ? doc.edge_errors
                : null;
            const ok = Boolean(
              resp.ok &&
              doc &&
              doc.ok !== false &&
              doc.edge_ok !== false &&
              !edgeErrors
            );
            const error =
              (doc && (doc.error || doc.edge_error)) ||
              (edgeErrors ? JSON.stringify(edgeErrors) : "") ||
              (!resp.ok ? `HTTP ${resp.status}` : (!doc ? "invalid JSON response" : ""));
            return { ok, status: resp.status, error, body: doc };
          } catch (err) {
            return {
              ok: false,
              status: 0,
              error: err && err.message ? err.message : String(err || "network error"),
              body: null,
            };
          }
        },
        sendPose(q, clutch = false, sessionId = "") {
          if (channel.readyState !== "open") return false;
          seq += 1;
          const msg = { seq, t_ms: Date.now(), q, clutch };
          if (sessionId) msg.session_id = sessionId;
          channel.send(JSON.stringify(msg));
          return true;
        },
        stop() {
          closed = true;
          channel.onmessage = null;
          channel.onclose = null;
          pc.onconnectionstatechange = null;
          closeVideo();
          pc.close();
        },
      };
    } catch (err) {
      closed = true;
      channel.onmessage = null;
      channel.onclose = null;
      pc.onconnectionstatechange = null;
      closeVideo();
      try {
        pc.close();
      } catch {
        // ignore close error
      }
      throw err;
    }
  }

  /**
   * Claim exclusive robot control on an existing WebRTC Peer using a local
   * USB-connected SO-101 leader arm (disabling torque and verifying 6-servo
   * EEPROM calibration on connect). Releasing control keeps the peer's live
   * video stream running so any viewer can take over next.
   */
  async function startLeaderControl({
    peer,
    arm = "b601",
    hz = 50,
    baudRate = 1000000,
    getClutch = () => false,
    isCancelled = () => false,
    onError = () => {},
    onStop = () => {},
  } = {}) {
    if (!peer || !peer.isOpen()) {
      throw new Error("WebRTC peer is not connected");
    }
    if (isCancelled()) {
      throw new Error("leader connect canceled");
    }
    const bus = await WebSerialFeetechBus.requestAndOpen({ baudRate });
    if (!peer.isOpen() || isCancelled()) {
      await bus.close();
      throw new Error(
        !peer.isOpen()
          ? "WebRTC peer disconnected during serial setup"
          : "leader connect canceled"
      );
    }
    let running = true;
    let sessionId = "";
    let claimed = null;
    let inFlightRelease = null;

    async function stop({ emergency = false, notifyServer = true } = {}) {
      if (!running) {
        if (emergency && notifyServer) {
          return await peer.releaseControl({ sessionId, emergency: true });
        }
        if (notifyServer && inFlightRelease) {
          return await inFlightRelease;
        }
        return { ok: true };
      }
      running = false;
      bus.setDisconnectListener(null);
      const releasePromise = notifyServer
        ? peer.releaseControl({ sessionId, emergency })
        : Promise.resolve({ ok: true });
      if (notifyServer) {
        inFlightRelease = releasePromise;
      }
      await bus.close();
      const releaseResult = await releasePromise;
      onStop(releaseResult);
      return releaseResult;
    }

    bus.setDisconnectListener(() => {
      if (running) {
        onError(new Error("SO-101 leader USB cable disconnected"));
        stop({ emergency: false, notifyServer: true });
      }
    });

    try {
      claimed = await peer.claimControl({ arm, hz });
      sessionId = claimed.sessionId;
    } catch (err) {
      running = false;
      bus.setDisconnectListener(null);
      await bus.close();
      throw err;
    }

    // If the leader USB cable was unplugged, the peer closed, or connect was canceled
    // while POST /teleop/start was in flight, immediately release the newly created lease.
    if (!running || !peer.isOpen() || isCancelled()) {
      const wasCanceled = Boolean(isCancelled());
      const peerClosed = !peer.isOpen();
      running = false;
      bus.setDisconnectListener(null);
      const releaseRes = await peer.releaseControl({ sessionId, emergency: wasCanceled });
      await bus.close();
      const err = new Error(
        wasCanceled
          ? "leader connect canceled during start"
          : (peerClosed
              ? "WebRTC peer disconnected during start"
              : "SO-101 leader USB cable disconnected during connect")
      );
      if (!releaseRes || !releaseRes.ok) {
        err.estopFailed = true;
        err.estopError = (releaseRes && releaseRes.error) || "edge stop failed";
      }
      throw err;
    }

    const periodMs = Math.max(10, Math.round(1000 / Math.max(10, Math.min(100, hz))));

    (async () => {
      let consecutiveErrors = 0;
      while (running) {
        const t0 = performance.now();
        try {
          const q = await bus.readRadians();
          consecutiveErrors = 0;
          if (!running || !peer.sendPose(q, Boolean(getClutch()), sessionId)) {
            break;
          }
        } catch (err) {
          if (!running) break;
          consecutiveErrors += 1;
          const fatal =
            bus._closed ||
            (err && (err.name === "NetworkError" || err.name === "InvalidStateError"));
          if (fatal || consecutiveErrors >= MAX_CONSECUTIVE_READ_ERRORS) {
            onError(err);
            break;
          }
        }
        const rem = periodMs - (performance.now() - t0);
        if (rem > 1 && running) {
          await new Promise((r) => setTimeout(r, rem));
        }
      }
      await stop({ emergency: false, notifyServer: true });
    })();

    return {
      sessionId: claimed.sessionId,
      arm: claimed.arm,
      mode: claimed.mode,
      calibration: bus.calibration,
      stop,
    };
  }

  /**
   * Convenience one-shot helper: connects a WebRTC peer and immediately claims
   * leader control (closing the peer when control stops).
   */
  async function startWebSerialTeleop({
    arm = "b601",
    hz = 50,
    baudRate = 1000000,
    token = "",
    videoCanvas = null,
    videoSource = "",
    onVideoFrame = null,
    getClutch = () => false,
    onTelemetry = () => {},
    onControlStatus = () => {},
    onError = () => {},
    onStop = () => {},
  } = {}) {
    let control = null;
    const peer = await connectWebRTCTeleop({
      token,
      videoCanvas,
      videoSource,
      onVideoFrame,
      onTelemetry,
      onControlStatus,
      onClose: () => {
        if (control) control.stop({ notifyServer: false });
      },
    });
    try {
      control = await startLeaderControl({
        peer,
        arm,
        hz,
        baudRate,
        getClutch,
        onError,
        onStop: () => {
          peer.stop();
          onStop();
        },
      });
    } catch (err) {
      peer.stop();
      throw err;
    }
    return {
      transport: peer.transport,
      peerId: peer.peerId,
      sessionId: control.sessionId,
      arm: control.arm,
      mode: control.mode,
      calibration: control.calibration,
      async stop(opts) {
        await control.stop(opts);
        peer.stop();
      },
    };
  }

  return {
    STS_MIDPOINT,
    STS_RESOLUTION,
    ADDR_MIN_POSITION_LIMIT,
    ADDR_HOMING_OFFSET,
    ADDR_TORQUE_ENABLE,
    ADDR_PRESENT_POSITION,
    feetechChecksum,
    buildWritePacket,
    buildReadPacket,
    buildSyncReadPacket,
    parseStatusPackets,
    ticksToRadians,
    WebSerialFeetechBus,
    connectWebRTCTeleop,
    startLeaderControl,
    startWebSerialTeleop,
  };
});
