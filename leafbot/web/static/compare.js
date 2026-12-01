/* Side-by-side model/config comparison controller */
(function () {
  "use strict";

  const UI = window.LeafbotUI;
  const idsA = { preprocess: "cmp-pre-a", roi: "cmp-roi-a", tta: "cmp-tta-a" };
  const idsB = { preprocess: "cmp-pre-b", roi: "cmp-roi-b", tta: "cmp-tta-b" };

  function renderPane(prefix, res) {
    const rec = res.record || {};
    const leaves = rec.leaves || [];
    document.getElementById("cmp-title-" + prefix).textContent = res.model_id;
    document.getElementById("cmp-stats-" + prefix).textContent =
      "Leaves: " + leaves.length + " | Latency: " + Number(rec.latency_ms || 0).toFixed(1) + " ms | Status: " + (rec.status || "ok");
    document.getElementById("cmp-img-" + prefix).src = res.overlay_url + "?t=" + Date.now();
  }

  async function onSubmit(ev) {
    ev.preventDefault();
    UI.showBanner("cmp-alert", "");
    const fileEl = document.getElementById("cmp-file");
    if (!fileEl.files || fileEl.files.length === 0) {
      UI.showBanner("cmp-alert", "Select an image to compare.");
      return;
    }
    const fd = new FormData();
    fd.append("file", fileEl.files[0]);
    fd.append("model_a", document.getElementById("cmp-model-a").value);
    fd.append("model_b", document.getElementById("cmp-model-b").value);
    fd.append("overrides_a", JSON.stringify(UI.readPipelineOverrides(idsA)));
    fd.append("overrides_b", JSON.stringify(UI.readPipelineOverrides(idsB)));

    const btn = document.getElementById("btn-cmp-run");
    btn.disabled = true;
    try {
      const data = await UI.apiJson("/api/compare", { method: "POST", body: fd });
      renderPane("a", data.left);
      renderPane("b", data.right);
      document.getElementById("cmp-output").classList.remove("hidden");
    } catch (err) {
      UI.showBanner("cmp-alert", err.message);
    } finally {
      btn.disabled = false;
    }
  }

  async function init() {
    try {
      await UI.populateModelSelect(document.getElementById("cmp-model-a"));
      await UI.populateModelSelect(document.getElementById("cmp-model-b"));
      await UI.populatePluginControls(idsA);
      await UI.populatePluginControls(idsB);
    } catch (err) {
      UI.showBanner("cmp-alert", err.message);
    }
    document.getElementById("cmp-form").addEventListener("submit", onSubmit);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
