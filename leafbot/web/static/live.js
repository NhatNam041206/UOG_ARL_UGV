/* Live page controller: MJPEG feed, WebSocket telemetry, and recorder toggle */
(function () {
  "use strict";

  const UI = window.LeafbotUI;
  let ws = null;
  let recording = false;

  const controlIds = {
    preprocess: "live-preprocess",
    roi: "live-roi",
    tracker: "live-tracker",
    tta: "live-tta"
  };

  function connectWs() {
    if (ws) {
      ws.close();
      ws = null;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(proto + "//" + window.location.host + "/ws/live");
    ws.onmessage = function (ev) {
      let msg = null;
      try {
        msg = JSON.parse(ev.data);
      } catch (_err) {
        return;
      }
      if (!msg || msg.type === "heartbeat") return;
      updateTelemetry(msg);
    };
  }

  function updateTelemetry(payload) {
    document.getElementById("stat-fps").textContent = Number(payload.live_fps || 0).toFixed(1);
    document.getElementById("stat-ms").textContent = Number(payload.latency_ms || 0).toFixed(1) + " ms";
    document.getElementById("stat-dropped").textContent = String(payload.dropped_frames || 0);
    document.getElementById("stat-status").textContent = payload.status || "ok";

    const timings = payload.timings_ms || {};
    const stageBody = document.getElementById("live-stages-body");
    const keys = Object.keys(timings);
    if (keys.length > 0) {
      stageBody.innerHTML = keys.map(function (k) {
        return "<tr><td>" + UI.escapeHtml(k) + '</td><td class="mono">' + Number(timings[k]).toFixed(2) + "</td></tr>";
      }).join("");
    }
    UI.renderLeafRows(document.getElementById("live-leaves-body"), payload.leaves || []);
  }

  async function startLive() {
    UI.showBanner("live-alert", "");
    const source = document.getElementById("live-source").value.trim();
    const modelId = document.getElementById("live-model").value;
    const overrides = UI.readPipelineOverrides(controlIds);
    try {
      await UI.apiJson("/api/live/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: source, model_id: modelId || null, overrides: overrides })
      });
      const img = document.getElementById("live-stream-img");
      img.src = "/api/live/stream.mjpg?t=" + Date.now();
      img.classList.remove("hidden");
      document.getElementById("live-placeholder").classList.add("hidden");
      connectWs();
    } catch (err) {
      UI.showBanner("live-alert", err.message);
    }
  }

  async function stopLive() {
    UI.showBanner("live-alert", "");
    try {
      await UI.apiJson("/api/live/stop", { method: "POST" });
      if (ws) {
        ws.close();
        ws = null;
      }
      const img = document.getElementById("live-stream-img");
      img.removeAttribute("src");
      img.classList.add("hidden");
      document.getElementById("live-placeholder").classList.remove("hidden");
      document.getElementById("stat-status").textContent = "stopped";
      recording = false;
      document.getElementById("btn-live-record").textContent = "Start Recording";
    } catch (err) {
      UI.showBanner("live-alert", err.message);
    }
  }

  async function toggleRecord() {
    UI.showBanner("live-alert", "");
    try {
      const res = await UI.apiJson("/api/live/record", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: !recording })
      });
      recording = Boolean(res.recording);
      document.getElementById("btn-live-record").textContent = recording ? "Stop Recording" : "Start Recording";
      if (res.recording_dir) {
        UI.showBanner("live-alert", (recording ? "Recording to: " : "Saved recording: ") + res.recording_dir, true);
      }
    } catch (err) {
      UI.showBanner("live-alert", err.message);
    }
  }

  async function init() {
    try {
      await UI.populateModelSelect(document.getElementById("live-model"));
      await UI.populatePluginControls(controlIds);
    } catch (err) {
      UI.showBanner("live-alert", err.message);
    }
    document.getElementById("btn-live-start").addEventListener("click", startLive);
    document.getElementById("btn-live-stop").addEventListener("click", stopLive);
    document.getElementById("btn-live-record").addEventListener("click", toggleRecord);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
