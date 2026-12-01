/* Image upload inference page controller */
(function () {
  "use strict";

  const UI = window.LeafbotUI;
  let lastPayload = null;
  const controlIds = { preprocess: "img-preprocess", roi: "img-roi", tta: "img-tta" };

  function renderResults(data) {
    const container = document.getElementById("img-results");
    container.innerHTML = "";
    const items = data.results || [];
    for (const item of items) {
      const card = document.createElement("section");
      card.className = "card";
      const rec = item.record || {};
      const leaves = rec.leaves || [];
      card.innerHTML =
        "<h2>" + UI.escapeHtml(item.filename) + ' <span class="muted">(' +
        UI.escapeHtml(item.model_id) + ", " + Number(rec.latency_ms || 0).toFixed(1) + " ms)</span></h2>" +
        '<div class="grid-2">' +
        '<div class="media-frame"><img src="' + UI.escapeHtml(item.overlay_url) + '" alt="Overlay result"></div>' +
        '<div><table><thead><tr><th>ID</th><th>Conf</th><th>Status</th><th>Reason</th><th>Side</th><th>Box</th></tr></thead>' +
        '<tbody class="leaf-tbody"></tbody></table></div>' +
        "</div>";
      UI.renderLeafRows(card.querySelector(".leaf-tbody"), leaves);
      container.appendChild(card);
    }
  }

  async function onSubmit(ev) {
    ev.preventDefault();
    UI.showBanner("img-alert", "");
    const filesInput = document.getElementById("img-files");
    if (!filesInput.files || filesInput.files.length === 0) {
      UI.showBanner("img-alert", "Please select at least one image.");
      return;
    }
    const fd = new FormData();
    for (const f of filesInput.files) {
      fd.append("files", f);
    }
    fd.append("model_id", document.getElementById("img-model").value);
    fd.append("overrides", JSON.stringify(UI.readPipelineOverrides(controlIds)));

    const btn = document.getElementById("btn-img-run");
    btn.disabled = true;
    try {
      const data = await UI.apiJson("/api/infer/image", { method: "POST", body: fd });
      lastPayload = data;
      document.getElementById("btn-img-download").disabled = false;
      renderResults(data);
    } catch (err) {
      UI.showBanner("img-alert", err.message);
    } finally {
      btn.disabled = false;
    }
  }

  async function init() {
    try {
      await UI.populateModelSelect(document.getElementById("img-model"));
      await UI.populatePluginControls(controlIds);
    } catch (err) {
      UI.showBanner("img-alert", err.message);
    }
    document.getElementById("img-form").addEventListener("submit", onSubmit);
    document.getElementById("btn-img-download").addEventListener("click", function () {
      if (lastPayload) UI.downloadJson(lastPayload, "leafbot_image_results.json");
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
