/* Registered models browser, SVG training curve renderer, sync, and Live default toggle */
(function () {
  "use strict";

  const UI = window.LeafbotUI;

  function renderSvgCurve(rows) {
    if (!rows || rows.length === 0) return '<div class="muted">No results.csv rows available.</div>';
    const w = 520;
    const h = 180;
    const pad = 28;
    const vals = rows.map(function (r) {
      return Number(r["metrics/mAP50(B)"] || r.mAP50 || r.map_50 || 0);
    });
    const maxV = Math.max(1.0, Math.max.apply(null, vals));
    const pts = vals.map(function (v, idx) {
      const x = pad + (rows.length > 1 ? (idx / (rows.length - 1)) * (w - 2 * pad) : 0);
      const y = h - pad - (v / maxV) * (h - 2 * pad);
      return x.toFixed(1) + "," + y.toFixed(1);
    }).join(" ");
    return (
      '<svg width="' + w + '" height="' + h + '" viewBox="0 0 ' + w + " " + h + '">' +
      '<rect x="0" y="0" width="' + w + '" height="' + h + '" fill="#0f1419" rx="6" />' +
      '<polyline fill="none" stroke="#38c172" stroke-width="2.5" points="' + pts + '" />' +
      '<text x="' + pad + '" y="18" fill="#8ea0b2" font-size="11">Val mAP@0.5 over ' + rows.length + " epoch(s)</text>" +
      "</svg>"
    );
  }

  async function setDefault(modelId) {
    UI.showBanner("mod-alert", "");
    try {
      await UI.apiJson("/api/models/" + encodeURIComponent(modelId) + "/default", { method: "POST" });
      UI.showBanner("mod-alert", "Default model for Live set to " + modelId, true);
      await loadModels();
    } catch (err) {
      UI.showBanner("mod-alert", err.message);
    }
  }

  async function loadModels() {
    UI.showBanner("mod-alert", "");
    try {
      const data = await UI.apiJson("/api/models?include_local=true");
      const models = data.models || [];
      const tbody = document.getElementById("mod-body");
      if (models.length === 0) {
        tbody.innerHTML = '<tr><td colspan="9" class="muted">No eligible models found in registry/models.yaml or models/.</td></tr>';
        return;
      }
      tbody.innerHTML = models.map(function (m) {
        const m50 = m.val_metrics && m.val_metrics.map_50 != null
          ? Number(m.val_metrics.map_50).toFixed(4)
          : (m.val_metrics && m.val_metrics.train_best_map50 != null ? Number(m.val_metrics.train_best_map50).toFixed(4) : "-");
        const shaShort = (m.sha256 || "").slice(0, 12);
        const defCell = m.is_default
          ? '<span class="badge ok">Default</span>'
          : (m.source === "models_dir"
              ? '<span class="muted">local</span>'
              : '<button type="button" class="secondary btn-default" data-id="' + UI.escapeHtml(m.id) + '">Set Default</button>');
        return (
          "<tr>" +
          '<td class="mono">' + UI.escapeHtml(m.id) + "</td>" +
          "<td>" + UI.escapeHtml(m.family) + "</td>" +
          "<td>" + UI.escapeHtml(m.size) + "</td>" +
          '<td class="mono">' + UI.escapeHtml(m.imgsz) + "</td>" +
          "<td>" + UI.escapeHtml(m.license) + "</td>" +
          '<td class="mono">' + UI.escapeHtml(shaShort) + "</td>" +
          '<td class="mono">' + UI.escapeHtml(m50) + "</td>" +
          '<td class="mono">' + UI.escapeHtml(m.gpu_type) + " / " + Number(m.train_time_s || 0).toFixed(1) + "s</td>" +
          "<td>" + defCell + "</td>" +
          "</tr>"
        );
      }).join("");

      tbody.querySelectorAll(".btn-default").forEach(function (btn) {
        btn.addEventListener("click", function () {
          setDefault(btn.getAttribute("data-id"));
        });
      });

      const withCurves = models.find(function (m) { return m.training_curves && m.training_curves.length > 0; });
      if (withCurves) {
        document.getElementById("mod-curves-card").classList.remove("hidden");
        document.getElementById("mod-curves-id").textContent = withCurves.id;
        document.getElementById("mod-curves-svg").innerHTML = renderSvgCurve(withCurves.training_curves);
      }
    } catch (err) {
      UI.showBanner("mod-alert", err.message);
    }
  }

  async function onSync() {
    UI.showBanner("mod-alert", "");
    const src = document.getElementById("sync-src").value.trim();
    try {
      const res = await UI.apiJson("/api/models/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source_root: src || null })
      });
      UI.showBanner("mod-alert", "Synced " + res.synced_count + " model(s).", true);
      await loadModels();
    } catch (err) {
      UI.showBanner("mod-alert", err.message);
    }
  }

  function init() {
    document.getElementById("btn-sync").addEventListener("click", onSync);
    loadModels();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
