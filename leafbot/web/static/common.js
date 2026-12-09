/* Shared offline API helpers for Leafbot Vision web UI */
(function () {
  "use strict";

  async function apiJson(url, options) {
    const resp = await fetch(url, options || {});
    const text = await resp.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : {};
    } catch (_err) {
      data = { detail: text };
    }
    if (!resp.ok) {
      const msg = (data && data.detail) ? String(data.detail) : ("HTTP " + resp.status);
      throw new Error(msg);
    }
    return data;
  }

  function escapeHtml(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showBanner(elId, msg, isInfo) {
    const el = document.getElementById(elId);
    if (!el) return;
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
    el.classList.toggle("info", Boolean(isInfo));
  }

  async function populateModelSelect(selectEl, preferredId) {
    const data = await apiJson("/api/models?include_local=true");
    selectEl.innerHTML = "";
    const models = data.models || [];
    if (models.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "-- No eligible models found (registry or models/) --";
      selectEl.appendChild(opt);
      return data;
    }
    const chosen = preferredId || data.default_model_id || models[0].id;
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      const m50 = m.val_metrics && m.val_metrics.map_50 != null
        ? " (mAP50=" + Number(m.val_metrics.map_50).toFixed(3) + ")"
        : "";
      opt.textContent = m.id + " [" + m.family + "]" + m50;
      if (m.id === chosen) opt.selected = true;
      selectEl.appendChild(opt);
    }
    return data;
  }

  async function populatePluginControls(cfgIds) {
    const cfg = await apiJson("/api/configs");
    const plugins = cfg.plugins || {};
    if (cfgIds.preprocess) {
      const el = document.getElementById(cfgIds.preprocess);
      if (el) {
        el.innerHTML = "";
        for (const name of (plugins.preprocessors || ["none"])) {
          const opt = document.createElement("option");
          opt.value = name;
          opt.textContent = name;
          if (name === "none") opt.selected = true;
          el.appendChild(opt);
        }
      }
    }
    if (cfgIds.roi) {
      const el = document.getElementById(cfgIds.roi);
      if (el) {
        el.innerHTML = "";
        for (const name of (plugins.rois || ["full"])) {
          const opt = document.createElement("option");
          opt.value = name;
          opt.textContent = name;
          if (name === "full") opt.selected = true;
          el.appendChild(opt);
        }
      }
    }
    if (cfgIds.tracker) {
      const el = document.getElementById(cfgIds.tracker);
      if (el) {
        el.innerHTML = "";
        const off = document.createElement("option");
        off.value = "off";
        off.textContent = "off";
        el.appendChild(off);
        for (const name of (plugins.trackers || ["iou", "bytetrack"])) {
          const opt = document.createElement("option");
          opt.value = name;
          opt.textContent = name;
          el.appendChild(opt);
        }
      }
    }
    return cfg;
  }

  function readPipelineOverrides(ids) {
    const ov = {};
    const preEl = ids.preprocess ? document.getElementById(ids.preprocess) : null;
    if (preEl && preEl.value) ov.preprocess = preEl.value;
    const roiEl = ids.roi ? document.getElementById(ids.roi) : null;
    if (roiEl && roiEl.value) ov.roi = roiEl.value;
    const ttaEl = ids.tta ? document.getElementById(ids.tta) : null;
    if (ttaEl) ov.tta = Boolean(ttaEl.checked);
    const trkEl = ids.tracker ? document.getElementById(ids.tracker) : null;
    if (trkEl) {
      if (trkEl.value === "off" || trkEl.value === "none") {
        ov.tracker = { type: "bytetrack", enabled: false };
      } else {
        ov.tracker = { type: trkEl.value, enabled: true };
      }
    }
    return ov;
  }

  function renderLeafRows(tbodyEl, leaves) {
    if (!tbodyEl) return;
    if (!leaves || leaves.length === 0) {
      tbodyEl.innerHTML = '<tr><td colspan="6" class="muted">No leaves detected.</td></tr>';
      return;
    }
    tbodyEl.innerHTML = leaves.map(function (leaf, idx) {
      const idStr = leaf.id != null ? "#" + leaf.id : "-" + (idx + 1);
      const box = Array.isArray(leaf.box) ? leaf.box.map(function (v) { return Math.round(v); }).join(", ") : "";
      const conf = leaf.conf != null ? Number(leaf.conf).toFixed(3) : "-";
      const status = leaf.status || "accepted";
      const reason = leaf.reason || "-";
      const side = leaf.side ? (leaf.side + (leaf.side_conf != null ? " (" + Number(leaf.side_conf).toFixed(2) + ")" : "")) : "-";
      return (
        "<tr>" +
        '<td class="mono">' + escapeHtml(idStr) + "</td>" +
        '<td class="mono">' + escapeHtml(conf) + "</td>" +
        '<td><span class="badge ' + escapeHtml(status) + '">' + escapeHtml(status) + "</span></td>" +
        '<td class="mono">' + escapeHtml(reason) + "</td>" +
        '<td class="mono">' + escapeHtml(side) + "</td>" +
        '<td class="mono">[' + escapeHtml(box) + "]</td>" +
        "</tr>"
      );
    }).join("");
  }

  function downloadJson(obj, filename) {
    const blob = new Blob([JSON.stringify(obj, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  window.LeafbotUI = {
    apiJson: apiJson,
    escapeHtml: escapeHtml,
    showBanner: showBanner,
    populateModelSelect: populateModelSelect,
    populatePluginControls: populatePluginControls,
    readPipelineOverrides: readPipelineOverrides,
    renderLeafRows: renderLeafRows,
    downloadJson: downloadJson
  };
})();
