/* Token-aware HTTP helpers for every page.
 *
 * The token can be a string or a function; callers keep ownership of where it
 * comes from. JSON responses are parsed defensively because a proxy or an older
 * server can answer with plain text.
 */
(function () {
  "use strict";

  function tokenValue(token) {
    return typeof token === "function" ? token() : token;
  }

  function headers(token) {
    const value = tokenValue(token);
    return value ? { "X-Rebot-Token": value } : {};
  }

  function timeoutSignal(ms) {
    if (!(ms > 0)) return undefined;
    if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
      return AbortSignal.timeout(ms);
    }
    return undefined;
  }

  async function request(url, options, token) {
    const opts = Object.assign({}, options || {});
    const timeoutMs = Number(opts.timeoutMs) || 0;
    delete opts.timeoutMs;
    if (timeoutMs > 0) {
      const ts = timeoutSignal(timeoutMs);
      if (ts) {
        if (!opts.signal) opts.signal = ts;
        else if (typeof AbortSignal.any === "function") opts.signal = AbortSignal.any([opts.signal, ts]);
      }
    }
    opts.headers = Object.assign({}, opts.headers || {}, headers(token));
    return fetch(url, opts);
  }

  async function readJson(response) {
    const text = await response.text();
    if (!text) return response.ok ? {} : { ok: false, error: "server said " + response.status };
    try {
      return JSON.parse(text);
    } catch (error) {
      const said = text.trim().slice(0, 300);
      return { ok: false, error: said || ("server said " + response.status) };
    }
  }

  async function getJson(url, token, options) {
    try {
      const response = await request(url, Object.assign({ cache: "no-store" }, options || {}), token);
      const data = await readJson(response);
      return { ok: response.ok && data.ok !== false, status: response.status, data: data };
    } catch (error) {
      return { ok: false, status: 0, data: { ok: false, error: error.message } };
    }
  }

  async function postJson(url, body, token, options) {
    try {
      const extra = options || {};
      const response = await request(url, Object.assign({}, extra, {
        method: "POST",
        headers: Object.assign({ "Content-Type": "application/json" }, extra.headers || {}),
        body: JSON.stringify(body || {}),
      }), token);
      const data = await readJson(response);
      return { ok: response.ok && data.ok !== false, status: response.status, data: data };
    } catch (error) {
      return { ok: false, status: 0, data: { ok: false, error: error.message } };
    }
  }

  async function postForm(url, form, token, options) {
    try {
      const response = await request(url, Object.assign({}, options || {}, {
        method: "POST",
        body: form,
      }), token);
      const data = await readJson(response);
      return { ok: response.ok && data.ok !== false, status: response.status, data: data };
    } catch (error) {
      return { ok: false, status: 0, data: { ok: false, error: error.message } };
    }
  }

  function readTokenFromLocation() {
    if (typeof location === "undefined") return "";
    const query = new URLSearchParams(location.search);
    const rawHash = location.hash.replace(/^#/, "");
    const hash = new URLSearchParams(rawHash);
    let stored = "";
    try { stored = localStorage.getItem("rebot.token") || ""; } catch (_e) {}
    const token = query.get("token") || hash.get("token") || stored;
    if (token && token !== stored) {
      try { localStorage.setItem("rebot.token", token); } catch (_e) {}
    }
    const hadQueryToken = query.has("token");
    const hadHashToken = hash.has("token");
    if (hadQueryToken || hadHashToken) {
      if (hadQueryToken) query.delete("token");
      if (hadHashToken) hash.delete("token");
      const qs = query.toString();
      const hs = hadHashToken ? hash.toString() : rawHash;
      const nextUrl = location.pathname + (qs ? "?" + qs : "") + (hs ? "#" + hs : "");
      try { history.replaceState({}, "", nextUrl); } catch (_e) {}
    }
    return token;
  }

  function waitForIce(pc, milliseconds) {
    if (!pc || pc.iceGatheringState === "complete" || pc.signalingState === "closed") {
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      const timer = setTimeout(done, milliseconds || 2500);
      function done() {
        clearTimeout(timer);
        pc.removeEventListener("icegatheringstatechange", check);
        pc.removeEventListener("signalingstatechange", check);
        resolve();
      }
      function check() {
        if (pc.iceGatheringState === "complete" || pc.signalingState === "closed") done();
      }
      pc.addEventListener("icegatheringstatechange", check);
      pc.addEventListener("signalingstatechange", check);
    });
  }

  const api = {
    headers: headers,
    request: request,
    getJson: getJson,
    postJson: postJson,
    postForm: postForm,
    readTokenFromLocation: readTokenFromLocation,
    waitForIce: waitForIce,
  };
  if (typeof window !== "undefined") window.RebotApi = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
