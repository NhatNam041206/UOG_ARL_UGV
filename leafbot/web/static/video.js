/* Video batch job upload, polling, playback, and JSONL download controller */
(function () {
  "use strict";

  const UI = window.LeafbotUI;
  let pollTimer = null;
  const controlIds = { preprocess: "vid-preprocess", roi: "vid-roi", tracker: "vid-tracker" };

  function renderJob(job) {
    document.getElementById("vid-job-card").classList.remove("hidden");
    document.getElementById("vid-job-id").textContent = job.job_id;
    const statusEl = document.getElementById("vid-job-status");
    statusEl.textContent = job.status;
    statusEl.className = "badge " + (job.status === "done" ? "ok" : job.status);

    const pct = Math.round(Number(job.progress || 0) * 100);
    document.getElementById("vid-progress-fill").style.width = pct + "%";
    document.getElementById("vid-progress-text").textContent =
      pct + "% (" + (job.frames_processed || 0) + " / " + (job.total_frames || "?") + " frames)";

    if (job.status === "failed") {
      UI.showBanner("vid-alert", "Job failed: " + (job.error || "unknown error"));
    }

    if (job.status === "done" && job.summary) {
      document.getElementById("vid-summary").classList.remove("hidden");
      document.getElementById("sum-lpf").textContent = Number(job.summary.leaves_per_frame || 0).toFixed(2);
      document.getElementById("sum-conf").textContent = Number(job.summary.mean_confidence || 0).toFixed(3);
      document.getElementById("sum-rej").textContent = (Number(job.summary.reject_rate || 0) * 100).toFixed(1) + "%";
      document.getElementById("sum-fps").textContent = Number(job.summary.fps || 0).toFixed(1);

      document.getElementById("vid-output").classList.remove("hidden");
      document.getElementById("vid-download-mp4").href = job.video_url;
      document.getElementById("vid-download-jsonl").href = job.jsonl_url;
      const player = document.getElementById("vid-player");
      player.src = job.video_url + "?t=" + Date.now();
    }
  }

  function startPolling(jobId) {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(async function () {
      try {
        const job = await UI.apiJson("/api/jobs/" + encodeURIComponent(jobId));
        renderJob(job);
        if (job.status === "done" || job.status === "failed") {
          clearInterval(pollTimer);
          pollTimer = null;
        }
      } catch (err) {
        clearInterval(pollTimer);
        pollTimer = null;
        UI.showBanner("vid-alert", err.message);
      }
    }, 500);
  }

  async function onSubmit(ev) {
    ev.preventDefault();
    UI.showBanner("vid-alert", "");
    const fileEl = document.getElementById("vid-file");
    if (!fileEl.files || fileEl.files.length === 0) {
      UI.showBanner("vid-alert", "Select a video file first.");
      return;
    }
    const fd = new FormData();
    fd.append("file", fileEl.files[0]);
    fd.append("model_id", document.getElementById("vid-model").value);
    fd.append("overrides", JSON.stringify(UI.readPipelineOverrides(controlIds)));

    document.getElementById("vid-summary").classList.add("hidden");
    document.getElementById("vid-output").classList.add("hidden");

    const btn = document.getElementById("btn-vid-submit");
    btn.disabled = true;
    try {
      const created = await UI.apiJson("/api/jobs/video", { method: "POST", body: fd });
      const initial = await UI.apiJson("/api/jobs/" + encodeURIComponent(created.job_id));
      renderJob(initial);
      if (initial.status !== "done" && initial.status !== "failed") {
        startPolling(created.job_id);
      }
    } catch (err) {
      UI.showBanner("vid-alert", err.message);
    } finally {
      btn.disabled = false;
    }
  }

  async function init() {
    try {
      await UI.populateModelSelect(document.getElementById("vid-model"));
      await UI.populatePluginControls(controlIds);
    } catch (err) {
      UI.showBanner("vid-alert", err.message);
    }
    document.getElementById("vid-form").addEventListener("submit", onSubmit);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
