/* Web Lab controller: module panel and parameter forms (generated from the capability API),
   live bar with apply, metrics strip, model picker, profile manager and clip manager. */
(function () {
  "use strict";

  const UI = window.LeafbotUI;
  const API = "/api/lab";
  const state = {
    caps: null,
    models: [],
    config: null, // working copy of the pipeline config shown in the forms
    paramEls: [], // [{mod, param, el}] for the parameters currently rendered
    profiles: [],
    selectedProfile: null, // {id, version, builtin}
    profileConfigSnapshot: null, // config of last loaded profile for Reset to profile
    thresholdDefaults: {
      detector_conf: 0.25,
      nms_iou: 0.6,
      accept_threshold: 0.55,
      tau_accept: 0.55,
      tau_reject: 0.35,
      min_hits: 2,
      ema_alpha: 0.6,
    },
    thrTimer: null,
    clips: [],
    selectedClip: null,
    snapshots: [],
    selectedSnap: null,
    lastDeletedSnapTrash: null,
    held: false,
    holdReason: null,
    dirty: false,
    lastStatus: null,
    ws: null,
    statusTimer: null,
    busy: false,
    streamOn: false,
  };

  function $(id) {
    return document.getElementById(id);
  }

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const key of Object.keys(attrs)) {
        if (key === "class") node.className = attrs[key];
        else node.setAttribute(key, attrs[key]);
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function alertBox(msg, isInfo) {
    UI.showBanner("lab-alert", msg || "", isInfo);
  }

  function setBusy(flag, label) {
    state.busy = flag;
    for (const id of ["lab-start", "lab-apply"]) {
      const btn = $(id);
      if (btn) btn.disabled = flag;
    }
    $("lab-apply-state").textContent = flag ? label || "Loading..." : "";
  }

  function jsonOpts(method, body) {
    return {
      method: method,
      headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    };
  }

  function formOpts(method, formData) {
    return { method: method, body: formData };
  }

  // ----- config helpers -------------------------------------------------------------------
  function setDotted(obj, dotted, value) {
    const parts = dotted.split(".");
    let cursor = obj;
    for (let i = 0; i < parts.length - 1; i++) {
      if (cursor[parts[i]] === undefined || cursor[parts[i]] === null) cursor[parts[i]] = {};
      cursor = cursor[parts[i]];
    }
    cursor[parts[parts.length - 1]] = value;
  }

  function getDotted(obj, dotted) {
    return dotted.split(".").reduce(function (acc, key) {
      return acc === undefined || acc === null ? undefined : acc[key];
    }, obj);
  }

  // Choice key per module: the field that names the plugin in the config.
  const CHOICE_KEY = {
    preprocess: "method",
    roi: "type",
    detector: "type",
    tracker: "type",
    guard: "type",
    classifier: "type",
    segmenter: "type",
  };

  function currentChoice(mod) {
    const key = CHOICE_KEY[mod.id];
    if (!key || !state.config) return null;
    const stage = state.config[mod.id] || {};
    return stage[key] !== undefined ? stage[key] : mod.choices[0];
  }

  function paramsFor(mod) {
    if (mod.params_by_choice && Object.keys(mod.params_by_choice).length) {
      const choice = currentChoice(mod);
      return mod.params_by_choice[choice] || [];
    }
    return mod.params || [];
  }

  function defaultsFor(params) {
    const out = {};
    for (const p of params) {
      if (p.default !== undefined && p.default !== null) out[p.name] = p.default;
    }
    return out;
  }

  function inputIdFor(mod, p) {
    return "p-" + mod.id + "-" + p.name.replace(/[^A-Za-z0-9_]/g, "_");
  }

  // ----- module panel -----------------------------------------------------------------------
  function renderModules() {
    const panel = $("module-panel");
    panel.innerHTML = "";
    state.paramEls = [];
    for (const mod of state.caps.modules) {
      const card = el("div", { class: "module-card" + (mod.kind === "planned" ? " planned" : "") });
      card.appendChild(el("h3", null, mod.label + (mod.kind === "planned" ? " (not built)" : "")));
      if (mod.kind === "planned") {
        card.appendChild(el("p", { class: "muted" }, mod.reason));
        panel.appendChild(card);
        continue;
      }
      if (mod.id === "source" || mod.id === "sinks") {
        card.appendChild(el("p", { class: "muted" }, mod.id === "source"
          ? "Source is set in the live bar above."
          : "Output sinks are not used by the Lab live page."));
        panel.appendChild(card);
        continue;
      }
      const controls = el("div", { class: "controls" });
      if (mod.toggleable) {
        const label = el("label", { class: "checkbox-field" });
        const box = el("input", { id: "tog-" + mod.id, type: "checkbox" });
        box.checked = Boolean(getDotted(state.config, mod.id + ".enabled"));
        label.appendChild(box);
        label.appendChild(document.createTextNode(" Enabled"));
        controls.appendChild(label);
      }
      if (mod.id === "level" && mod.choices.length) {
        const field = el("div", { class: "field" });
        field.appendChild(el("label", { for: "choice-level" }, "Depth level"));
        const select = el("select", { id: "choice-level" });
        for (const lvl of mod.choices) {
          select.appendChild(el("option", { value: lvl }, lvl));
        }
        select.value = (state.config && state.config.level) || mod.default || "L1";
        select.addEventListener("change", function () {
          onLevelChange(select.value);
        });
        field.appendChild(select);
        controls.appendChild(field);
      }
      if (CHOICE_KEY[mod.id] && mod.choices.length) {
        const field = el("div", { class: "field" });
        field.appendChild(el("label", { for: "choice-" + mod.id }, "Plugin"));
        const select = el("select", { id: "choice-" + mod.id });
        for (const name of mod.choices) {
          const opt = el("option", { value: name }, name);
          select.appendChild(opt);
        }
        select.value = currentChoice(mod);
        select.addEventListener("change", function () {
          onChoiceChange(mod, select.value);
        });
        field.appendChild(select);
        controls.appendChild(field);
      }
      if (mod.id === "preprocess" && mod.preset_choices && mod.preset_choices.length) {
        const pfield = el("div", { class: "field" });
        pfield.appendChild(el("label", { for: "preprocess-preset-quick" }, "Preset"));
        const pselect = el("select", { id: "preprocess-preset-quick" });
        for (const pname of mod.preset_choices) {
          pselect.appendChild(el("option", { value: pname }, pname));
        }
        const curMethod = currentChoice(mod);
        const curPreset = getDotted(state.config, "preprocess.preset");
        pselect.value = curMethod === "preset" && curPreset ? String(curPreset) : "none";
        pselect.addEventListener("change", function () {
          const chosen = pselect.value;
          const prev = state.config.preprocess || {};
          const next = Object.assign({}, defaultsFor(mod.params_by_choice.preset || []), {
            method: "preset",
            preset: chosen,
          });
          if (chosen === "custom") {
            next.steps =
              Array.isArray(prev.steps) && prev.steps.length
                ? prev.steps
                : [{ method: "grayworld" }, { method: "clahe_lab" }];
          } else {
            next.steps = [];
          }
          state.config.preprocess = next;
          const pluginSel = $("choice-preprocess");
          if (pluginSel) pluginSel.value = "preset";
          renderParams(mod);
        });
        pfield.appendChild(pselect);
        controls.appendChild(pfield);
      }
      card.appendChild(controls);
      const grid = el("div", { class: "param-grid", id: "params-" + mod.id });
      card.appendChild(grid);
      panel.appendChild(card);
      renderParams(mod);
    }
  }

  function renderParams(mod) {
    const grid = $("params-" + mod.id);
    if (!grid) return;
    grid.innerHTML = "";
    state.paramEls = state.paramEls.filter(function (entry) {
      return entry.mod.id !== mod.id;
    });
    for (const p of paramsFor(mod)) {
      const current = getDotted(state.config, mod.id + "." + p.name);
      const value = current !== undefined ? current : p.default;
      const field = el("div", { class: "field" });
      const id = inputIdFor(mod, p);
      const label = el("label", { for: id }, p.name + (p.nullable ? " (optional)" : ""));
      field.appendChild(label);
      let input;
      if (p.enum) {
        input = el("select", { id: id });
        for (const opt of p.enum) input.appendChild(el("option", { value: String(opt) }, String(opt)));
        input.value = value === null || value === undefined ? "" : String(value);
      } else if (p.type === "boolean") {
        input = el("input", { id: id, type: "checkbox" });
        input.checked = Boolean(value);
      } else if (p.type === "number" || p.type === "integer") {
        input = el("input", { id: id, type: "number", step: p.type === "integer" ? "1" : "any" });
        if (p.minimum !== undefined) input.setAttribute("min", String(p.minimum));
        if (p.maximum !== undefined) input.setAttribute("max", String(p.maximum));
        input.value = value === null || value === undefined ? "" : String(value);
      } else if (p.type === "string") {
        input = el("input", { id: id, type: "text" });
        input.value = value === null || value === undefined ? "" : String(value);
      } else if (p.type === "list") {
        input = el("input", { id: id, type: "text" });
        input.value = JSON.stringify(Array.isArray(value) ? value : []);
      } else {
        input = el("input", { id: id, type: "text", readonly: "readonly" });
        input.value = JSON.stringify(value === undefined ? null : value);
      }
      field.appendChild(input);
      if (p.help) field.appendChild(el("div", { class: "param-help" }, p.help));
      grid.appendChild(field);
      state.paramEls.push({ mod: mod, param: p, el: input });
    }
  }

  function onLevelChange(level) {
    if (!state.config) state.config = {};
    state.config.level = level;
    const clsType = (state.config.classifier && state.config.classifier.type) || "none";
    const segType = (state.config.segmenter && state.config.segmenter.type) || "none";
    const hltType = (state.config.health && state.config.health.type) || "none";
    if (level === "L1") {
      state.config.classifier = { type: "none" };
      state.config.segmenter = { type: "none" };
      state.config.health = { type: "none" };
    } else if (level === "L2") {
      if (clsType === "none") state.config.classifier = { type: "passthrough_coffee" };
      state.config.segmenter = { type: "none" };
      state.config.health = { type: "none" };
    } else if (level === "L3") {
      if (clsType === "none") state.config.classifier = { type: "passthrough_coffee" };
      if (segType === "none") state.config.segmenter = { type: "classical_grabcut" };
      state.config.health = { type: "none" };
    } else if (level === "L4") {
      if (clsType === "none") state.config.classifier = { type: "passthrough_coffee" };
      if (segType === "none") state.config.segmenter = { type: "classical_grabcut" };
      if (hltType === "none") state.config.health = { type: "dummy_health" };
    }
    setFormDirty(true, "Level changed to " + level + " — click Apply changes or Start");
    renderModules();
  }

  function onChoiceChange(mod, choice) {
    const key = CHOICE_KEY[mod.id];
    const previous = state.config[mod.id] || {};
    const next = { [key]: choice };
    if (previous.enabled !== undefined) next.enabled = previous.enabled;
    Object.assign(next, defaultsFor(mod.params_by_choice[choice] || []));
    state.config[mod.id] = next;
    renderParams(mod);
  }

  function readParam(entry) {
    const p = entry.param;
    const el = entry.el;
    if (p.enum) return el.value === "" && p.nullable ? null : el.value;
    if (p.type === "boolean") return el.checked;
    if (p.type === "number" || p.type === "integer") {
      if (el.value.trim() === "") {
        if (p.nullable) return null;
        throw new Error(p.name + " needs a number.");
      }
      const num = p.type === "integer" ? parseInt(el.value, 10) : parseFloat(el.value);
      if (Number.isNaN(num)) throw new Error(p.name + " is not a valid number.");
      return num;
    }
    if (p.type === "string") {
      const text = el.value;
      if (text === "" && p.nullable) return null;
      return text;
    }
    if (p.type === "list") {
      const raw = el.value.trim();
      if (!raw) return [];
      try {
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) throw new Error("must be a JSON list");
        return parsed;
      } catch (err) {
        throw new Error(p.name + " must be a JSON list (" + err.message + ").");
      }
    }
    return getDotted(state.config, entry.mod.id + "." + p.name);
  }

  function collectConfig() {
    const cfg = JSON.parse(JSON.stringify(state.config || {}));
    for (const mod of state.caps.modules) {
      if (mod.kind !== "stage" || mod.id === "source" || mod.id === "sinks") continue;
      if (mod.id === "level") {
        const select = $("choice-level");
        if (select) cfg.level = select.value;
        continue;
      }
      if (mod.toggleable) {
        const box = $("tog-" + mod.id);
        if (box) setDotted(cfg, mod.id + ".enabled", box.checked);
      }
      if (CHOICE_KEY[mod.id]) {
        const select = $("choice-" + mod.id);
        if (select) setDotted(cfg, mod.id + "." + CHOICE_KEY[mod.id], select.value);
      }
    }
    for (const entry of state.paramEls) {
      setDotted(cfg, entry.mod.id + "." + entry.param.name, readParam(entry));
    }
    return cfg;
  }

  function reloadFormFrom(config) {
    state.config = JSON.parse(JSON.stringify(config || {}));
    if (!state.caps) return;
    renderModules();
    renderThresholdPanel();
  }

  function setFormDirty(flag, reason) {
    state.dirty = Boolean(flag);
    const badge = $("lab-dirty-badge");
    if (!badge) return;
    badge.classList.toggle("hidden", !state.dirty);
    badge.textContent = reason || "Unsaved / unapplied changes";
  }

  function findModelIdForConfig(cfg) {
    const det = cfg && cfg.detector ? cfg.detector : null;
    if (!det) return "";
    const w = String(det.weights || det.engine || "").replace(/\\/g, "/");
    if (!w) return "";
    for (const m of state.models) {
      const mw = String(m.weights || "").replace(/\\/g, "/");
      if (mw && (mw === w || mw.endsWith("/" + w) || w.endsWith("/" + mw))) {
        return m.id;
      }
      // Match models/<dir>/... against local:<dir>
      if (m.id && m.id.startsWith("local:")) {
        const stem = m.id.slice("local:".length);
        if (w.indexOf("/" + stem + "/") !== -1 || w.startsWith("models/" + stem + "/")) {
          return m.id;
        }
      }
    }
    return "";
  }

  function updateTruthStrip(st) {
    const detEl = $("lab-actual-detector");
    const warnEl = $("lab-model-mismatch");
    if (!detEl || !warnEl) return;
    if (!st || !st.active) {
      const cfgDet = state.config && state.config.detector ? state.config.detector : null;
      const previewLabel = cfgDet
        ? cfgDet.type + (cfgDet.weights ? " (" + String(cfgDet.weights).replace(/\\/g, "/").split("/").slice(-2).join("/") + ")" : "")
        : "none";
      detEl.textContent = "Actual detector: stopped (configured: " + previewLabel + ")";
      warnEl.classList.add("hidden");
      return;
    }
    const label = st.actual_detector_label || st.actual_detector_type || "unknown";
    detEl.textContent = "Actual detector: " + label;
    const dropdownModel = $("lab-model") ? $("lab-model").value : "";
    const dropdownDiffers =
      Boolean(dropdownModel) && Boolean(st.model_id) && dropdownModel !== st.model_id;
    const isMismatch = Boolean(st.model_mismatch) || dropdownDiffers;
    warnEl.classList.toggle("hidden", !isMismatch);
    if (isMismatch) {
      warnEl.textContent = dropdownDiffers
        ? "WARNING: running " + label + " (dropdown selected '" + dropdownModel + "' — click Apply changes)"
        : "WARNING: running " + label + " differs from requested '" + (st.requested_model_id || st.model_id || "?") + "'";
    }
  }

  function syncConfigFromModelDropdown() {
    const chosenId = $("lab-model") ? $("lab-model").value : "";
    setFormDirty(true, chosenId ? "Model changed to '" + chosenId + "' — click Apply or Start" : "Using profile detector — click Apply or Start");
    if (chosenId && state.config) {
      const m = state.models.find(function (row) { return row.id === chosenId; });
      if (m && m.source === "models_dir" && m.detector_type) {
        const prev = state.config.detector || {};
        const nextDet = { type: m.detector_type, weights: m.weights };
        if (m.input_size) nextDet.imgsz = Number(m.input_size);
        if (m.detector_type === "openvino") {
          nextDet.device = "CPU";
          if (m.precision === "int8" || m.precision === "fp16" || m.precision === "fp32") {
            nextDet.precision = m.precision;
          }
        }
        if (prev.type === m.detector_type && prev.conf !== undefined) {
          nextDet.conf = prev.conf;
        }
        state.config.detector = nextDet;
        if (!state.config.confidence) state.config.confidence = {};
        if (m.calibrator) state.config.confidence.calibrator = m.calibrator;
        renderModules();
        renderThresholdPanel();
      }
    }
    renderModelRows({});
    updateTruthStrip(state.lastStatus);
  }

  // ----- models ------------------------------------------------------------------------------
  async function loadModels() {
    const data = await UI.apiJson(API + "/models");
    state.models = data.models || [];
    const select = $("lab-model");
    select.innerHTML = "";
    select.appendChild(el("option", { value: "" }, "(from profile)"));
    for (const m of state.models) {
      select.appendChild(el("option", { value: m.id }, m.id + " [" + m.family + "]"));
    }
    if (data.default_model_id) select.value = data.default_model_id;
    for (const abId of ["ab-model-a", "ab-model-b"]) {
      const abSel = $(abId);
      if (!abSel) continue;
      const prev = abSel.value;
      abSel.innerHTML = "";
      abSel.appendChild(el("option", { value: "" }, "(from profile)"));
      for (const m of state.models) {
        abSel.appendChild(el("option", { value: m.id }, m.id + " [" + m.family + "]"));
      }
      if (prev) abSel.value = prev;
    }
    renderModelRows(data);
  }

  function fmtBytes(n) {
    if (!n) return "0 B";
    if (n > 1e9) return (n / 1e9).toFixed(2) + " GB";
    if (n > 1e6) return (n / 1e6).toFixed(1) + " MB";
    return (n / 1e3).toFixed(0) + " kB";
  }

  function renderModelRows(data) {
    const body = $("model-rows");
    body.innerHTML = "";
    if (!state.models.length) {
      body.appendChild(el("tr", null)).appendChild(el("td", { colspan: "8", class: "muted" }, "No eligible models. Run models sync first."));
      return;
    }
    for (const m of state.models) {
      const tr = el("tr", { class: m.id === $("lab-model").value ? "selected" : "" });
      tr.appendChild(el("td", { class: "mono" }, m.id));
      tr.appendChild(el("td", null, m.available_formats.join(", ") || "-"));
      tr.appendChild(el("td", null, m.input_size + " px"));
      tr.appendChild(el("td", null, fmtBytes(m.size_on_disk_bytes)));
      tr.appendChild(el("td", null, m.measured.fps !== null ? m.measured.fps.toFixed(1) : "not measured"));
      tr.appendChild(el("td", null, m.measured.map_50 !== null ? m.measured.map_50.toFixed(3) : "not measured"));
      tr.appendChild(el("td", null, m.license));
      const btn = el("button", { type: "button", class: "secondary" }, "Use");
      btn.addEventListener("click", function () {
        $("lab-model").value = m.id;
        syncConfigFromModelDropdown();
        if (state.statusActive) applyNow();
      });
      tr.appendChild(el("td", null)).appendChild(btn);
      body.appendChild(tr);
    }
  }

  // ----- live bar ----------------------------------------------------------------------------
  function liveBody() {
    const mode = $("lab-display-mode") ? $("lab-display-mode").value : "passed+uncertain";
    const labels = $("lab-show-labels") ? $("lab-show-labels").checked : true;
    const masks = $("lab-show-masks") ? $("lab-show-masks").checked : true;
    return {
      source: $("lab-source").value.trim(),
      model_id: $("lab-model").value || null,
      config: collectConfig(),
      pacing: $("lab-pacing").value,
      loop_video: $("lab-loop").checked,
      display_mode: mode,
      show_labels: labels,
      show_masks: masks,
      raw_overlay: mode === "raw",
    };
  }

  function showFormErrors(message) {
    const box = $("lab-form-errors");
    if (!message) {
      box.classList.add("hidden");
      box.textContent = "";
      return;
    }
    box.textContent = message;
    box.classList.remove("hidden");
  }

  function connectWs() {
    if (state.ws) {
      state.ws.close();
      state.ws = null;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    state.ws = new WebSocket(proto + "//" + window.location.host + "/ws/live");
    state.ws.onmessage = function (ev) {
      let msg = null;
      try {
        msg = JSON.parse(ev.data);
      } catch (_err) {
        return;
      }
      if (!msg || msg.type === "heartbeat") return;
      state.lastPayload = msg;
      renderMetrics(msg);
    };
  }

  function renderMetrics(payload) {
    $("m-fps").textContent = Number(payload.live_fps || 0).toFixed(1);
    $("m-drop").textContent = String(payload.dropped_frames || 0);
    const leaves = payload.leaves || [];
    const counts = { accepted: 0, uncertain: 0, rejected: 0 };
    const reasons = {};
    for (const leaf of leaves) {
      const status = leaf.status || "accepted";
      counts[status] = (counts[status] || 0) + 1;
      if (leaf.reason) reasons[leaf.reason] = (reasons[leaf.reason] || 0) + 1;
    }
    $("m-acc").textContent = String(counts.accepted);
    $("m-unc").textContent = String(counts.uncertain);
    $("m-rej").textContent = String(counts.rejected);
    $("m-reasons").textContent = Object.keys(reasons).length
      ? "Rejection reasons: " + Object.keys(reasons).map(function (k) { return k + " x" + reasons[k]; }).join(", ")
      : "";
    const timings = payload.timings_ms || {};
    const stageBody = $("m-stages");
    const keys = Object.keys(timings);
    if (keys.length) {
      stageBody.innerHTML = keys.map(function (k) {
        return "<tr><td>" + UI.escapeHtml(k) + '</td><td class="mono">' + Number(timings[k]).toFixed(2) + "</td></tr>";
      }).join("");
    }
    const mode = $("lab-display-mode") ? $("lab-display-mode").value : "passed+uncertain";
    let shown = leaves;
    if (mode === "passed") {
      shown = leaves.filter(function (leaf) { return leaf.status === "accepted"; });
    } else if (mode === "passed+uncertain") {
      shown = leaves.filter(function (leaf) { return leaf.status !== "rejected"; });
    } else if (mode === "rejected") {
      shown = leaves.filter(function (leaf) { return leaf.status === "rejected"; });
    }
    UI.renderLeafRows($("m-leaves"), shown);
    updateThresholdReadout(payload, counts);
    if (payload.held !== undefined) {
      updateHoldUi(Boolean(payload.held), payload.hold_reason || null);
    }
  }

  function updateHoldUi(isHeld, reason) {
    state.held = Boolean(isHeld);
    state.holdReason = reason || null;
    const holdBtn = $("lab-hold");
    const relBtn = $("lab-release");
    const badge = $("lab-held-badge");
    const box = $("hold-actions");
    if (holdBtn) holdBtn.classList.toggle("hidden", state.held);
    if (relBtn) relBtn.classList.toggle("hidden", !state.held);
    if (badge) {
      badge.classList.toggle("hidden", !state.held);
      badge.textContent = reason && reason !== "manual" ? "HELD (" + reason + ")" : "HELD";
    }
    if (box) box.classList.toggle("is-held", state.held);
    for (const id of ["btn-snap-save", "btn-snap-neg", "btn-snap-missed"]) {
      const btn = $(id);
      if (btn) btn.disabled = !state.held;
    }
    const hint = $("snap-action-state");
    if (hint && !hint.dataset.custom) {
      hint.textContent = state.held
        ? "Frame is HELD" + (reason ? " (" + reason + ")" : "") +
          ". Tune thresholds/display live on this frame, save snapshot, or press H / Release."
        : "Hold a frame (press H or click Hold) to tune on a frozen image or save a snapshot.";
    }
  }

  function updateThresholdReadout(payload, counts) {
    const acceptThr = Number(
      getDotted(state.config || {}, "confidence.accept_threshold") ??
        payload.accept_threshold ??
        0.55
    );
    const leaves = payload.leaves || [];
    const wouldPass =
      payload.would_pass_at_threshold !== undefined
        ? payload.would_pass_at_threshold
        : leaves.filter(function (lf) { return Number(lf.conf ?? 0) >= acceptThr; }).length;
    const wpEl = $("thr-would-pass");
    if (wpEl) {
      wpEl.textContent = wouldPass + " would pass at threshold " + acceptThr.toFixed(2);
    }
    const cntEl = $("thr-counts");
    if (cntEl) {
      cntEl.textContent =
        "acc=" + counts.accepted + " | unc=" + counts.uncertain + " | rej=" + counts.rejected;
    }
    if (payload.score_histogram) {
      renderScoreHistogram(payload.score_histogram, acceptThr);
    }
  }

  function renderScoreHistogram(hist, acceptThr) {
    const box = $("thr-histogram");
    if (!box) return;
    const counts = (hist && hist.counts) || [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const maxVal = Math.max(1, Math.max.apply(null, counts));
    const w = 320;
    const h = 58;
    const padL = 8;
    const padR = 8;
    const padB = 14;
    const plotW = w - padL - padR;
    const plotH = h - padB - 6;
    const barW = plotW / 10;
    const bars = counts
      .map(function (c, i) {
        const bh = Math.round((c / maxVal) * plotH);
        const x = padL + i * barW + 2;
        const y = 6 + (plotH - bh);
        return (
          '<rect x="' +
          x.toFixed(1) +
          '" y="' +
          y.toFixed(1) +
          '" width="' +
          (barW - 4).toFixed(1) +
          '" height="' +
          bh +
          '" fill="#38bdf8" opacity="0.75"/>'
        );
      })
      .join("");
    const tx = padL + Math.max(0, Math.min(1, Number(acceptThr || 0.55))) * plotW;
    box.innerHTML =
      '<svg viewBox="0 0 ' +
      w +
      " " +
      h +
      '" width="100%" height="' +
      h +
      '" role="img" aria-label="Score histogram">' +
      '<rect x="0" y="0" width="' +
      w +
      '" height="' +
      h +
      '" fill="#0f172a" rx="6" stroke="#2b3544"/>' +
      bars +
      '<line x1="' +
      tx.toFixed(1) +
      '" y1="4" x2="' +
      tx.toFixed(1) +
      '" y2="' +
      (h - padB) +
      '" stroke="#22c55e" stroke-width="2"/>' +
      '<text x="' +
      padL +
      '" y="' +
      (h - 3) +
      '" font-size="9" fill="#94a3b8">0.0</text>' +
      '<text x="' +
      (w / 2 - 18) +
      '" y="' +
      (h - 3) +
      '" font-size="9" fill="#94a3b8">scores (n=' +
      (hist.total || 0) +
      ")</text>" +
      '<text x="' +
      (w - 22) +
      '" y="' +
      (h - 3) +
      '" font-size="9" fill="#94a3b8">1.0</text></svg>';
  }

  const THRESHOLD_SPECS = [
    { key: "detector_conf", path: "detector.conf", label: "Detector conf floor", min: 0, max: 1, step: 0.01, isInt: false, guardOnly: false },
    { key: "nms_iou", path: "postprocess.nms_iou", label: "NMS IoU", min: 0, max: 1, step: 0.01, isInt: false, guardOnly: false },
    { key: "accept_threshold", path: "confidence.accept_threshold", label: "Calibrated accept_threshold", min: 0, max: 1, step: 0.01, isInt: false, guardOnly: false },
    { key: "tau_accept", path: "guard.tau_accept", label: "Guard tau_accept", min: 0, max: 1, step: 0.01, isInt: false, guardOnly: true },
    { key: "tau_reject", path: "guard.tau_reject", label: "Guard tau_reject", min: 0, max: 1, step: 0.01, isInt: false, guardOnly: true },
    { key: "min_hits", path: "guard.min_hits", label: "Guard min_hits", min: 1, max: 15, step: 1, isInt: true, guardOnly: true },
    { key: "ema_alpha", path: "guard.ema_alpha", label: "Guard ema_alpha", min: 0.05, max: 1, step: 0.05, isInt: false, guardOnly: true },
  ];

  function renderThresholdPanel() {
    const grid = $("thr-sliders");
    if (!grid) return;
    grid.innerHTML = "";
    const cfg = state.config || {};
    const profCfg = state.profileConfigSnapshot || null;
    const guardOn = Boolean(getDotted(cfg, "guard.enabled"));
    for (const spec of THRESHOLD_SPECS) {
      const curRaw = getDotted(cfg, spec.path);
      const defVal = state.thresholdDefaults[spec.key];
      const curVal = curRaw !== undefined && curRaw !== null ? Number(curRaw) : Number(defVal);
      const profRaw = profCfg ? getDotted(profCfg, spec.path) : undefined;
      const row = el("div", { class: "thr-row" + (spec.guardOnly && !guardOn ? " guard-off" : "") });
      row.appendChild(el("label", { for: "thr-num-" + spec.key }, spec.label));
      const range = el("input", {
        id: "thr-rng-" + spec.key,
        type: "range",
        min: String(spec.min),
        max: String(spec.max),
        step: String(spec.step),
        value: String(curVal),
      });
      const num = el("input", {
        id: "thr-num-" + spec.key,
        type: "number",
        min: String(spec.min),
        max: String(spec.max),
        step: String(spec.step),
        value: String(curVal),
      });
      const onChange = function (valStr) {
        const parsed = spec.isInt ? parseInt(valStr, 10) : parseFloat(valStr);
        if (Number.isNaN(parsed)) return;
        range.value = String(parsed);
        num.value = String(parsed);
        setDotted(state.config, spec.path, parsed);
        scheduleThresholdApply(spec.key, parsed);
      };
      range.addEventListener("input", function () { onChange(range.value); });
      num.addEventListener("change", function () { onChange(num.value); });
      row.appendChild(range);
      row.appendChild(num);
      const profTxt = profRaw !== undefined && profRaw !== null ? String(profRaw) : "-";
      row.appendChild(
        el("div", { class: "thr-meta mono" }, "default: " + defVal + " | profile: " + profTxt)
      );
      grid.appendChild(row);
    }
    const acceptThr = Number(getDotted(cfg, "confidence.accept_threshold") ?? 0.55);
    renderScoreHistogram((state.lastPayload && state.lastPayload.score_histogram) || { counts: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], total: 0 }, acceptThr);
  }

  function scheduleThresholdApply(key, value) {
    if (state.thrTimer) clearTimeout(state.thrTimer);
    state.thrTimer = setTimeout(function () {
      const patch = {};
      patch[key] = value;
      applyThresholdsPatch(patch);
    }, 80);
  }

  async function applyThresholdsPatch(patch) {
    const errBox = $("thr-error");
    if (errBox) {
      errBox.classList.add("hidden");
      errBox.textContent = "";
    }
    try {
      const res = await UI.apiJson(API + "/live/thresholds", jsonOpts("POST", patch));
      if (res.config) {
        state.config = res.config;
        renderModules();
      }
      if (res.live && res.live.latest) {
        state.lastPayload = res.live.latest;
        renderMetrics(res.live.latest);
      } else {
        updateThresholdReadout(
          { leaves: [], accept_threshold: res.accept_threshold, would_pass_at_threshold: res.would_pass_at_threshold },
          res.counts || { accepted: 0, uncertain: 0, rejected: 0 }
        );
      }
      if (state.streamOn) {
        $("lab-stream").src = "/api/live/stream.mjpg?t=" + Date.now();
      }
    } catch (err) {
      if (errBox) {
        errBox.textContent = err.message;
        errBox.classList.remove("hidden");
      }
    }
  }

  async function resetThresholdsToProfile() {
    if (!state.profileConfigSnapshot) {
      alertBox("Load a profile first to reset thresholds to its stored values.");
      return;
    }
    const patch = {};
    for (const spec of THRESHOLD_SPECS) {
      const v = getDotted(state.profileConfigSnapshot, spec.path);
      if (v !== undefined && v !== null) {
        patch[spec.key] = v;
        setDotted(state.config, spec.path, v);
      }
    }
    renderThresholdPanel();
    await applyThresholdsPatch(patch);
    alertBox("Thresholds reset to profile values.", true);
  }

  async function saveThresholdsIntoProfile() {
    const sel = state.selectedProfile;
    if (!sel || sel.builtin) {
      alertBox("Select a user profile first (built-in profiles are read-only; duplicate one to save).");
      return;
    }
    await updateProfile();
    state.profileConfigSnapshot = JSON.parse(JSON.stringify(state.config || {}));
    renderThresholdPanel();
  }

  async function pollStatus() {
    try {
      const st = await UI.apiJson(API + "/live/status");
      state.lastStatus = st;
      state.statusActive = Boolean(st.active);
      const isPaused = Boolean(st.paused);
      const isHeld = Boolean(st.held);
      updateHoldUi(isHeld, st.hold_reason || null);
      updateTruthStrip(st);
      const pauseBtn = $("lab-pause");
      const resumeBtn = $("lab-resume");
      if (pauseBtn && resumeBtn) {
        pauseBtn.classList.toggle("hidden", isPaused);
        resumeBtn.classList.toggle("hidden", !isPaused);
      }
      const modePrefix = isHeld
        ? "HELD (" + (st.hold_reason || "manual") + "): "
        : isPaused
          ? "Paused: "
          : "Running: ";
      const text = st.active
        ? modePrefix + (st.model_id || "?") + " on " + (st.source || "?") +
          " (" + (st.pacing || "realtime") + ", frames=" + (st.processed_frames || 0) + ")" +
          (st.last_apply ? " | last apply: " + st.last_apply.message : "")
        : "Stopped.";
      if (!state.busy) $("lab-apply-state").textContent = text;
      if (st.last_apply && st.last_apply.ok === false) alertBox(st.last_apply.message);
      if (!st.active && state.streamOn) {
        stopStream();
      }
    } catch (_err) {
      /* transient */
    }
  }

  function startStream() {
    state.streamOn = true;
    const img = $("lab-stream");
    img.src = "/api/live/stream.mjpg?t=" + Date.now();
    img.classList.remove("hidden");
    $("lab-placeholder").classList.add("hidden");
  }

  function stopStream() {
    state.streamOn = false;
    const img = $("lab-stream");
    img.removeAttribute("src");
    img.classList.add("hidden");
    $("lab-placeholder").classList.remove("hidden");
  }

  async function startLive() {
    alertBox("");
    showFormErrors("");
    setBusy(true, "Loading model...");
    try {
      const res = await UI.apiJson(API + "/live/start", jsonOpts("POST", liveBody()));
      if (res && res.config) {
        reloadFormFrom(res.config);
      }
      setFormDirty(false);
      state.lastStatus = res;
      state.lastPayload = null;
      startStream();
      connectWs();
      state.statusActive = true;
      updateTruthStrip(res);
    } catch (err) {
      showFormErrors(err.message);
      alertBox(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function applyNow() {
    alertBox("");
    showFormErrors("");
    setBusy(true, "Applying...");
    try {
      const res = await UI.apiJson(API + "/live/apply", jsonOpts("POST", liveBody()));
      if (res && res.config) {
        reloadFormFrom(res.config);
      }
      setFormDirty(false);
      if (res.live) {
        state.lastStatus = res.live;
        updateTruthStrip(res.live);
      }
      if (res.applied === "fallback") {
        alertBox("Apply failed, previous session restored: " + res.error);
      } else if (res.applied === "stored") {
        $("lab-apply-state").textContent = "Not running: settings stored for the next Start.";
      } else {
        $("lab-apply-state").textContent = "Applied (" + res.applied + ")" +
          (res.restart_fields && res.restart_fields.length ? ": restarted for " + res.restart_fields.join(", ") : "");
      }
      if (res.live && res.live.active && !state.streamOn) {
        startStream();
        connectWs();
      }
    } catch (err) {
      showFormErrors(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function stopLive() {
    alertBox("");
    try {
      await UI.apiJson(API + "/live/stop", { method: "POST" });
      stopStream();
      if (state.ws) {
        state.ws.close();
        state.ws = null;
      }
      state.statusActive = false;
      $("lab-apply-state").textContent = "Stopped.";
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function pauseLive() {
    alertBox("");
    try {
      await UI.apiJson(API + "/live/pause", { method: "POST" });
      await pollStatus();
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function resumeLive() {
    alertBox("");
    try {
      await UI.apiJson(API + "/live/resume", { method: "POST" });
      await pollStatus();
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function stepLive() {
    alertBox("");
    try {
      const st = await UI.apiJson(API + "/live/step", jsonOpts("POST", { steps: 1 }));
      if (st.latest) {
        state.lastPayload = st.latest;
        renderMetrics(st.latest);
      }
      await pollStatus();
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function holdLive() {
    alertBox("");
    try {
      const st = await UI.apiJson(API + "/live/hold", { method: "POST" });
      if ($("snap-action-state")) delete $("snap-action-state").dataset.custom;
      updateHoldUi(Boolean(st.held), st.hold_reason || "manual");
      if (st.latest) {
        state.lastPayload = st.latest;
        renderMetrics(st.latest);
      }
      if (state.streamOn) {
        $("lab-stream").src = "/api/live/stream.mjpg?t=" + Date.now();
      }
      await pollStatus();
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function releaseLive() {
    alertBox("");
    try {
      const st = await UI.apiJson(API + "/live/release", { method: "POST" });
      if ($("snap-action-state")) delete $("snap-action-state").dataset.custom;
      updateHoldUi(Boolean(st.held), null);
      if (state.streamOn) {
        $("lab-stream").src = "/api/live/stream.mjpg?t=" + Date.now();
      }
      await pollStatus();
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function toggleHoldHotkey(ev) {
    if (ev.ctrlKey || ev.altKey || ev.metaKey) return;
    const tag = (ev.target && ev.target.tagName ? ev.target.tagName : "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select" || (ev.target && ev.target.isContentEditable)) {
      return;
    }
    if (String(ev.key || "").toLowerCase() !== "h") return;
    ev.preventDefault();
    if (state.held) await releaseLive();
    else await holdLive();
  }

  async function applyAutoHold() {
    alertBox("");
    const mode = $("lab-auto-hold") ? $("lab-auto-hold").value : "off";
    const nVal = $("lab-auto-hold-n") ? parseInt($("lab-auto-hold-n").value, 10) : 3;
    if ($("lab-auto-hold-n")) $("lab-auto-hold-n").disabled = mode !== "zero_after_n";
    try {
      await UI.apiJson(
        API + "/live/auto-hold",
        jsonOpts("POST", { mode: mode, min_streak: Number.isFinite(nVal) ? nVal : 3 })
      );
    } catch (err) {
      alertBox(err.message);
    }
  }

  // ----- snapshots (held frames) -------------------------------------------------------------
  async function saveHeldSnapshot(opts) {
    alertBox("");
    const o = opts || {};
    const body = {
      name: $("snap-name") && $("snap-name").value.trim() ? $("snap-name").value.trim() : null,
      format: $("snap-format") ? $("snap-format").value : "png",
      include_annotated: $("snap-annotated") ? $("snap-annotated").checked : true,
      leaf_missed: Boolean(o.leaf_missed),
      export_as_negative: Boolean(o.export_as_negative),
      profile_id: state.selectedProfile ? state.selectedProfile.id : null,
    };
    try {
      const snap = await UI.apiJson(API + "/snapshots", jsonOpts("POST", body));
      const hint = $("snap-action-state");
      if (hint) {
        hint.dataset.custom = "1";
        if (o.export_as_negative) {
          hint.textContent = "Saved '" + snap.name + "' and exported to negatives/webcam/snapshots/.";
        } else if (o.leaf_missed) {
          hint.textContent = "Saved '" + snap.name + "' tagged 'leaf-missed' (sidecar only, not in negatives/).";
        } else {
          hint.textContent = "Saved snapshot '" + snap.name + "' (" + snap.format.toUpperCase() + ").";
        }
      }
      if ($("snap-name")) $("snap-name").value = "";
      await loadSnapshots();
      await loadStorage();
      await selectSnapshot(snap.id);
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function loadSnapshots() {
    const q = $("snap-q") ? $("snap-q").value.trim() : "";
    const url = API + "/snapshots" + (q ? "?q=" + encodeURIComponent(q) : "");
    try {
      const data = await UI.apiJson(url);
      state.snapshots = data.snapshots || [];
      renderSnapshotRows();
    } catch (_err) {
      /* ignore transient */
    }
  }

  function renderSnapshotRows() {
    const tbody = $("snap-rows");
    if (!tbody) return;
    tbody.innerHTML = "";
    if (!state.snapshots.length) {
      const tr = el("tr");
      tr.appendChild(el("td", { colspan: "6", class: "muted" }, "No snapshots yet."));
      tbody.appendChild(tr);
      return;
    }
    for (const s of state.snapshots) {
      const tr = el("tr", {
        class: state.selectedSnap && state.selectedSnap.id === s.id ? "selected" : "",
      });
      const tdImg = el("td");
      tdImg.appendChild(
        el("img", {
          src: API + "/snapshots/" + encodeURIComponent(s.id) + "/image?kind=" + (s.has_annotated ? "annotated" : "raw"),
          alt: s.name,
          class: "clip-thumb",
        })
      );
      tr.appendChild(tdImg);
      tr.appendChild(el("td", null, s.name));
      const c = s.counts || {};
      tr.appendChild(
        el(
          "td",
          { class: "mono" },
          "#" + (s.frame_id ?? 0) + " (a=" + (c.accepted || 0) + " u=" + (c.uncertain || 0) + " r=" + (c.rejected || 0) + ")"
        )
      );
      const tdTags = el("td");
      if (s.leaf_missed) tdTags.appendChild(el("span", { class: "badge-tag badge-missed" }, "leaf-missed"));
      if (s.exported_negative) tdTags.appendChild(el("span", { class: "badge-tag badge-neg" }, "negative"));
      if (!s.leaf_missed && !s.exported_negative) {
        tdTags.appendChild(el("span", { class: "muted" }, s.hold_reason || "manual"));
      }
      tr.appendChild(tdTags);
      tr.appendChild(
        el("td", { class: "mono" }, (s.format || "png").toUpperCase() + " " + Math.round((s.size_bytes || 0) / 1024) + " KB")
      );
      tr.appendChild(el("td", { class: "muted mono" }, String(s.created_utc || "").replace("T", " ").slice(0, 19)));
      tr.addEventListener("click", function () { selectSnapshot(s.id); });
      tbody.appendChild(tr);
    }
  }

  async function selectSnapshot(snapId) {
    try {
      const s = await UI.apiJson(API + "/snapshots/" + encodeURIComponent(snapId));
      state.selectedSnap = s;
      renderSnapshotRows();
      renderSnapshotDetail(s);
    } catch (err) {
      alertBox(err.message);
    }
  }

  function renderSnapshotDetail(s) {
    const box = $("snap-detail");
    if (!box) return;
    box.innerHTML = "";
    box.classList.remove("hidden");
    box.appendChild(el("h3", null, "Snapshot: " + s.name));
    const kind = s.has_annotated ? "annotated" : "raw";
    const imgEl = el("img", {
      src: API + "/snapshots/" + encodeURIComponent(s.id) + "/image?kind=" + kind + "&t=" + Date.now(),
      alt: s.name,
      class: "snap-preview",
    });
    box.appendChild(imgEl);
    if (s.has_annotated) {
      const toggleRow = el("div", { class: "controls" });
      const bRaw = el("button", { type: "button", class: "secondary" }, "Preview raw");
      const bAnn = el("button", { type: "button", class: "secondary" }, "Preview annotated");
      bRaw.addEventListener("click", function () {
        imgEl.src = API + "/snapshots/" + encodeURIComponent(s.id) + "/image?kind=raw&t=" + Date.now();
      });
      bAnn.addEventListener("click", function () {
        imgEl.src = API + "/snapshots/" + encodeURIComponent(s.id) + "/image?kind=annotated&t=" + Date.now();
      });
      toggleRow.appendChild(bRaw);
      toggleRow.appendChild(bAnn);
      box.appendChild(toggleRow);
    }
    const renameRow = el("div", { class: "controls" });
    const nameIn = el("input", { type: "text", value: s.name });
    const btnRename = el("button", { type: "button", class: "secondary" }, "Rename");
    btnRename.addEventListener("click", async function () {
      try {
        const updated = await UI.apiJson(
          API + "/snapshots/" + encodeURIComponent(s.id),
          jsonOpts("PATCH", { name: nameIn.value.trim() })
        );
        state.selectedSnap = updated;
        await loadSnapshots();
        renderSnapshotDetail(updated);
      } catch (err) {
        alertBox(err.message);
      }
    });
    renameRow.appendChild(nameIn);
    renameRow.appendChild(btnRename);
    box.appendChild(renameRow);

    const actions = el("div", { class: "controls" });
    const btnMissed = el(
      "button",
      { type: "button", class: "secondary" },
      s.leaf_missed ? "Unmark leaf-missed" : "Mark as leaf-missed"
    );
    btnMissed.addEventListener("click", async function () {
      try {
        const updated = await UI.apiJson(
          API + "/snapshots/" + encodeURIComponent(s.id),
          jsonOpts("PATCH", { leaf_missed: !s.leaf_missed })
        );
        state.selectedSnap = updated;
        await loadSnapshots();
        renderSnapshotDetail(updated);
      } catch (err) {
        alertBox(err.message);
      }
    });
    const btnNeg = el("button", { type: "button", class: "secondary" }, "Export no-leaf negative");
    btnNeg.disabled = Boolean(s.leaf_missed);
    btnNeg.addEventListener("click", async function () {
      try {
        await UI.apiJson(API + "/snapshots/" + encodeURIComponent(s.id) + "/negative", { method: "POST" });
        await loadSnapshots();
        await loadStorage();
        await selectSnapshot(s.id);
        alertBox("Exported snapshot to negatives/webcam/snapshots/ and manifest.csv.", true);
      } catch (err) {
        alertBox(err.message);
      }
    });
    const dlRaw = el(
      "a",
      {
        class: "button-link",
        href: API + "/snapshots/" + encodeURIComponent(s.id) + "/image?kind=raw&download=1",
        download: "",
      },
      "Download raw"
    );
    const dlJson = el(
      "a",
      {
        class: "button-link",
        href: API + "/snapshots/" + encodeURIComponent(s.id) + "/sidecar",
        download: "",
      },
      "Download JSON"
    );
    const btnDel = el("button", { type: "button", class: "danger" }, "Delete (to trash)");
    btnDel.addEventListener("click", async function () {
      try {
        const res = await UI.apiJson(
          API + "/snapshots/" + encodeURIComponent(s.id) + "?confirm=true",
          { method: "DELETE" }
        );
        state.lastDeletedSnapTrash = res.trash_id;
        if ($("btn-snap-undo")) $("btn-snap-undo").classList.remove("hidden");
        state.selectedSnap = null;
        box.classList.add("hidden");
        await loadSnapshots();
        await loadStorage();
        alertBox("Moved snapshot to snapshots/.trash/. Click Undo delete to restore.", true);
      } catch (err) {
        alertBox(err.message);
      }
    });
    actions.appendChild(btnMissed);
    actions.appendChild(btnNeg);
    actions.appendChild(dlRaw);
    if (s.has_annotated) {
      actions.appendChild(
        el(
          "a",
          {
            class: "button-link",
            href: API + "/snapshots/" + encodeURIComponent(s.id) + "/image?kind=annotated&download=1",
            download: "",
          },
          "Download annotated"
        )
      );
    }
    actions.appendChild(dlJson);
    actions.appendChild(btnDel);
    box.appendChild(actions);

    const thr = s.thresholds || {};
    box.appendChild(
      el(
        "p",
        { class: "muted mono" },
        "source=" + s.source + " | model=" + (s.model_id || "-") + " | profile=" + (s.profile_id || "-") +
          " | accept=" + (thr.accept_threshold ?? "-") + " | conf=" + (thr.detector_conf ?? "-") +
          " | nms=" + (thr.nms_iou ?? "-")
      )
    );
  }

  async function undoSnapshotDelete() {
    if (!state.lastDeletedSnapTrash) return;
    try {
      const restored = await UI.apiJson(
        API + "/snapshots/trash/" + encodeURIComponent(state.lastDeletedSnapTrash) + "/restore",
        { method: "POST" }
      );
      state.lastDeletedSnapTrash = null;
      if ($("btn-snap-undo")) $("btn-snap-undo").classList.add("hidden");
      await loadSnapshots();
      await loadStorage();
      await selectSnapshot(restored.id);
      alertBox("Restored snapshot '" + restored.name + "'.", true);
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function applyDisplayOptions() {
    const mode = $("lab-display-mode") ? $("lab-display-mode").value : "passed+uncertain";
    const labels = $("lab-show-labels") ? $("lab-show-labels").checked : true;
    const masks = $("lab-show-masks") ? $("lab-show-masks").checked : true;
    if ($("lab-raw")) $("lab-raw").checked = mode === "raw";
    if (state.lastPayload) renderMetrics(state.lastPayload);
    try {
      await UI.apiJson(
        API + "/live/overlay",
        jsonOpts("POST", { display_mode: mode, show_labels: labels, show_masks: masks })
      );
      if (state.streamOn) {
        $("lab-stream").src = "/api/live/stream.mjpg?t=" + Date.now();
      }
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function toggleRawOverlay() {
    const raw = $("lab-raw").checked;
    if ($("lab-display-mode")) {
      $("lab-display-mode").value = raw ? "raw" : "passed+uncertain";
    }
    await applyDisplayOptions();
  }

  // ----- A/B compare -------------------------------------------------------------------------
  function renderAbSide(title, side) {
    const box = el("div", { class: "ab-side" });
    box.appendChild(el("h3", null, title + ": " + side.profile_name));
    box.appendChild(
      el(
        "p",
        { class: "muted mono" },
        "model=" + (side.model_id || side.detector_type) + " | guard=" + (side.guard_enabled ? "on" : "off")
      )
    );
    if (side.video_url) {
      const vid = el("video", { controls: "controls", src: side.video_url, class: "ab-media" });
      box.appendChild(vid);
    } else if (side.overlay_url) {
      box.appendChild(el("img", { src: side.overlay_url, alt: title, class: "ab-media" }));
    }
    const m = side.metrics || {};
    const strip = el("div", { class: "metrics" });
    const stats = [
      ["FPS", Number(m.fps || 0).toFixed(1)],
      ["ms", Number(m.total_ms || 0).toFixed(1)],
      ["Acc", String(m.accepted || 0)],
      ["Unc", String(m.uncertain || 0)],
      ["Rej", String(m.rejected || 0)],
    ];
    for (const pair of stats) {
      const sb = el("div", { class: "stat-box" });
      sb.appendChild(el("div", { class: "stat-label" }, pair[0]));
      sb.appendChild(el("div", { class: "stat-value" }, pair[1]));
      strip.appendChild(sb);
    }
    box.appendChild(strip);
    const reasons = m.reject_reasons || {};
    const rKeys = Object.keys(reasons);
    if (rKeys.length) {
      box.appendChild(
        el(
          "p",
          { class: "muted" },
          "Reasons: " + rKeys.map(function (k) { return k + " x" + reasons[k]; }).join(", ")
        )
      );
    }
    return box;
  }

  function renderAbResults(res) {
    const container = $("ab-results");
    container.innerHTML = "";
    container.appendChild(renderAbSide("Side A", res.left));
    container.appendChild(renderAbSide("Side B", res.right));
    container.classList.remove("hidden");
  }

  async function runAbImage() {
    alertBox("");
    const file = $("ab-image").files[0];
    if (!file) return alertBox("Choose an image file for A/B compare.");
    const fd = new FormData();
    fd.append("file", file);
    fd.append("profile_a", $("ab-profile-a").value);
    fd.append("profile_b", $("ab-profile-b").value);
    if ($("ab-model-a").value) fd.append("model_a", $("ab-model-a").value);
    if ($("ab-model-b").value) fd.append("model_b", $("ab-model-b").value);
    fd.append("raw_overlay", $("lab-raw").checked ? "true" : "false");
    if ($("lab-display-mode")) fd.append("display_mode", $("lab-display-mode").value);
    if ($("lab-show-labels")) fd.append("show_labels", $("lab-show-labels").checked ? "true" : "false");
    $("ab-state").textContent = "Running Side A then Side B sequentially...";
    try {
      const res = await UI.apiJson(API + "/compare/image", formOpts("POST", fd));
      renderAbResults(res);
      $("ab-state").textContent = "Done (sequential A/B on image).";
    } catch (err) {
      $("ab-state").textContent = "";
      alertBox(err.message);
    }
  }

  async function runAbClip() {
    alertBox("");
    const clipId = $("ab-clip").value;
    if (!clipId) return alertBox("Choose a stored clip for A/B compare.");
    const body = {
      clip_id: clipId,
      profile_a: $("ab-profile-a").value,
      profile_b: $("ab-profile-b").value,
      model_a: $("ab-model-a").value || null,
      model_b: $("ab-model-b").value || null,
      raw_overlay: $("lab-raw").checked,
      display_mode: $("lab-display-mode") ? $("lab-display-mode").value : "passed+uncertain",
      show_labels: $("lab-show-labels") ? $("lab-show-labels").checked : true,
    };
    $("ab-state").textContent = "Running Side A then Side B sequentially on clip...";
    try {
      const res = await UI.apiJson(API + "/compare/clip", jsonOpts("POST", body));
      renderAbResults(res);
      $("ab-state").textContent = "Done (sequential A/B on clip).";
    } catch (err) {
      $("ab-state").textContent = "";
      alertBox(err.message);
    }
  }

  // ----- profiles ----------------------------------------------------------------------------
  async function loadProfiles() {
    const q = $("profile-q").value.trim();
    const data = await UI.apiJson(API + "/profiles" + (q ? "?q=" + encodeURIComponent(q) : ""));
    state.profiles = data.profiles || [];
    const body = $("profile-rows");
    body.innerHTML = "";
    for (const p of state.profiles) {
      const tr = el("tr", { class: state.selectedProfile && state.selectedProfile.id === p.id ? "selected" : "" });
      const link = el("a", { href: "#" }, p.name + (p.id === data.default_id ? " (startup default)" : ""));
      link.addEventListener("click", function (ev) {
        ev.preventDefault();
        selectProfile(p.id);
      });
      tr.appendChild(el("td", null)).appendChild(link);
      tr.appendChild(el("td", null, (p.tags || []).join(", ")));
      const kind = p.builtin ? (p.valid ? "built-in" : "built-in (invalid)") : "user";
      tr.appendChild(el("td", null, kind));
      const mStatus = p.model_status === "missing" ? "model file missing" : (p.model_status || "ok");
      tr.appendChild(
        el("td", { class: p.model_status === "missing" ? "badge-missing" : "muted" }, mStatus)
      );
      body.appendChild(tr);
    }
    for (const id of ["diff-a", "diff-b", "ab-profile-a", "ab-profile-b"]) {
      const select = $(id);
      if (!select) continue;
      const previous = select.value;
      select.innerHTML = "";
      for (const p of state.profiles) select.appendChild(el("option", { value: p.id }, p.name));
      if (previous) select.value = previous;
    }
  }

  async function selectProfile(id) {
    alertBox("");
    try {
      const p = await UI.apiJson(API + "/profiles/" + encodeURIComponent(id));
      state.selectedProfile = { id: p.id, version: p.version, builtin: p.builtin, valid: p.valid };
      if (!p.valid) {
        alertBox("Built-in profile is not valid: " + p.error);
        return;
      }
      state.profileConfigSnapshot = JSON.parse(JSON.stringify(p.config || {}));
      reloadFormFrom(p.config);
      if (p.model_id && state.models.some(function (m) { return m.id === p.model_id; })) {
        $("lab-model").value = p.model_id;
      } else {
        $("lab-model").value = findModelIdForConfig(p.config);
      }
      renderModelRows({});
      setFormDirty(false);
      updateTruthStrip(state.lastStatus);
      $("profile-name").value = p.builtin ? "" : p.name;
      $("profile-notes").value = p.notes || "";
      $("profile-tags").value = (p.tags || []).join(", ");
      $("profile-detail").textContent =
        "Loaded '" +
        p.name +
        "'" +
        (p.builtin ? " (read-only: duplicate to edit)" : "") +
        (p.model_status === "missing" ? " — WARNING: model file missing (" + (p.missing_files || []).join("; ") + ")" : "");
      $("btn-profile-export").setAttribute("href", API + "/profiles/" + encodeURIComponent(p.id) + "/export");
      await loadProfiles();
    } catch (err) {
      alertBox(err.message);
    }
  }

  function tagList() {
    return $("profile-tags").value.split(",").map(function (t) { return t.trim(); }).filter(Boolean);
  }

  async function saveNewProfile() {
    alertBox("");
    try {
      const body = {
        name: $("profile-name").value.trim(),
        notes: $("profile-notes").value,
        tags: tagList(),
        config: collectConfig(),
        model_id: $("lab-model").value || null,
      };
      const created = await UI.apiJson(API + "/profiles", jsonOpts("POST", body));
      await selectProfile(created.id);
      alertBox("Saved profile '" + created.name + "'.", true);
    } catch (err) {
      showFormErrors(err.message);
      alertBox(err.message);
    }
  }

  async function updateProfile() {
    alertBox("");
    const sel = state.selectedProfile;
    if (!sel || sel.builtin) {
      alertBox("Select a user profile first (built-in profiles are read-only).");
      return;
    }
    try {
      const body = {
        base_version: sel.version,
        name: $("profile-name").value.trim(),
        notes: $("profile-notes").value,
        tags: tagList(),
        config: collectConfig(),
        model_id: $("lab-model").value || null,
      };
      const updated = await UI.apiJson(API + "/profiles/" + encodeURIComponent(sel.id), jsonOpts("PUT", body));
      state.selectedProfile = { id: updated.id, version: updated.version, builtin: false, valid: true };
      alertBox("Profile updated.", true);
      await loadProfiles();
    } catch (err) {
      showFormErrors(err.message);
      alertBox(err.message);
    }
  }

  async function duplicateProfile() {
    const sel = state.selectedProfile;
    if (!sel) return alertBox("Select a profile first.");
    try {
      const dup = await UI.apiJson(API + "/profiles/" + encodeURIComponent(sel.id) + "/duplicate", jsonOpts("POST", {}));
      await selectProfile(dup.id);
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function deleteProfile() {
    const sel = state.selectedProfile;
    if (!sel || sel.builtin) return alertBox("Only user profiles can be deleted.");
    if (!window.confirm("Move this profile to the trash? You can undo until the next delete.")) return;
    try {
      const res = await UI.apiJson(API + "/profiles/" + encodeURIComponent(sel.id) + "?confirm=true", { method: "DELETE" });
      state.lastProfileTrash = res.trash_id;
      $("btn-profile-undo").classList.remove("hidden");
      state.selectedProfile = null;
      alertBox("Moved to trash. Use 'Undo delete' to restore.", true);
      await loadProfiles();
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function undoProfileDelete() {
    if (!state.lastProfileTrash) return;
    try {
      const restored = await UI.apiJson(API + "/profiles/trash/" + encodeURIComponent(state.lastProfileTrash) + "/restore", { method: "POST" });
      state.lastProfileTrash = null;
      $("btn-profile-undo").classList.add("hidden");
      await loadProfiles();
      await selectProfile(restored.id);
      alertBox("Restored.", true);
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function setDefaultProfile() {
    const sel = state.selectedProfile;
    if (!sel) return alertBox("Select a profile first.");
    try {
      await UI.apiJson(API + "/profiles/default", jsonOpts("POST", { id: sel.id }));
      await loadProfiles();
      alertBox("Startup default set.", true);
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function importProfile(ev) {
    ev.preventDefault();
    const file = $("profile-import-file").files[0];
    if (!file) return alertBox("Choose a YAML file first.");
    const fd = new FormData();
    fd.append("file", file);
    try {
      const created = await UI.apiJson(API + "/profiles/import", formOpts("POST", fd));
      await selectProfile(created.id);
      alertBox("Imported '" + created.name + "'.", true);
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function diffProfiles() {
    const a = $("diff-a").value;
    const b = $("diff-b").value;
    if (!a || !b) return alertBox("Choose two profiles to compare.");
    try {
      const res = await UI.apiJson(API + "/profiles/diff?a=" + encodeURIComponent(a) + "&b=" + encodeURIComponent(b));
      const table = $("diff-table");
      const body = table.querySelector("tbody");
      body.innerHTML = "";
      if (res.identical) {
        body.appendChild(el("tr", null)).appendChild(el("td", { colspan: "3", class: "muted" }, "Identical."));
      }
      for (const row of res.changes) {
        const tr = el("tr", null);
        tr.appendChild(el("td", { class: "mono" }, row.path));
        tr.appendChild(el("td", { class: "mono" }, JSON.stringify(row.a)));
        tr.appendChild(el("td", { class: "mono" }, JSON.stringify(row.b)));
        body.appendChild(tr);
      }
      table.classList.remove("hidden");
    } catch (err) {
      alertBox(err.message);
    }
  }

  // ----- storage and clips ------------------------------------------------------------------
  async function loadStorage() {
    const st = await UI.apiJson(API + "/storage");
    const pct = Math.min(100, st.percent || 0);
    const bar = $("storage-bar");
    bar.style.width = pct + "%";
    bar.classList.toggle("warn", pct >= 80 && pct < 100);
    bar.classList.toggle("full", pct >= 100);
    $("storage-text").textContent = fmtBytes(st.used_bytes) + " of " + fmtBytes(st.quota_bytes) + " used. " + st.privacy;
    $("quota-gb").value = (st.quota_bytes / 1024 ** 3).toFixed(2);
  }

  async function setQuota() {
    const gb = parseFloat($("quota-gb").value);
    if (!(gb > 0)) return alertBox("Quota must be a positive number of GB.");
    try {
      await UI.apiJson(API + "/storage/quota", jsonOpts("PUT", { quota_gb: gb }));
      await loadStorage();
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function loadClips() {
    const data = await UI.apiJson(API + "/clips");
    state.clips = data.clips || [];
    const body = $("clip-rows");
    body.innerHTML = "";
    if (!state.clips.length) {
      body.appendChild(el("tr", null)).appendChild(el("td", { colspan: "8", class: "muted" }, "No clips yet."));
    }
    for (const c of state.clips) {
      const tr = el("tr", { class: state.selectedClip && state.selectedClip.id === c.id ? "selected" : "" });
      const thumb = el("img", { class: "clip-thumb", alt: "", src: API + "/clips/" + encodeURIComponent(c.id) + "/thumbnail" });
      tr.appendChild(el("td", null)).appendChild(thumb);
      const link = el("a", { href: "#" }, c.name);
      link.addEventListener("click", function (ev) {
        ev.preventDefault();
        selectClip(c.id);
      });
      tr.appendChild(el("td", null)).appendChild(link);
      tr.appendChild(el("td", null, c.duration_s !== null && c.duration_s !== undefined ? c.duration_s.toFixed(1) + " s" : "-"));
      tr.appendChild(el("td", null, c.fps ? Number(c.fps).toFixed(1) : "-"));
      tr.appendChild(el("td", null, c.width ? c.width + "x" + c.height : "-"));
      tr.appendChild(el("td", null, c.frames || 0));
      tr.appendChild(el("td", null, fmtBytes(c.size_bytes)));
      tr.appendChild(el("td", null, c.source));
      body.appendChild(tr);
    }
    const abClip = $("ab-clip");
    if (abClip) {
      const prev = abClip.value;
      abClip.innerHTML = "";
      if (!state.clips.length) {
        abClip.appendChild(el("option", { value: "" }, "-- no clips --"));
      } else {
        for (const c of state.clips) {
          abClip.appendChild(el("option", { value: c.id }, c.name + " (" + c.frames + "f)"));
        }
      }
      if (prev) abClip.value = prev;
    }
  }

  async function selectClip(id) {
    alertBox("");
    try {
      const meta = await UI.apiJson(API + "/clips/" + encodeURIComponent(id));
      state.selectedClip = meta;
      renderClipDetail(meta);
      await loadClips();
    } catch (err) {
      alertBox(err.message);
    }
  }

  function renderClipDetail(meta) {
    const box = $("clip-detail");
    box.innerHTML = "";
    box.classList.remove("hidden");
    const cid = encodeURIComponent(meta.id);
    box.appendChild(el("h3", null, meta.name + " (" + meta.source + ")"));
    box.appendChild(el("p", { class: "muted" }, "Frames: " + meta.frames + ", fps: " + meta.fps + " (" + (meta.fps_source || "file") + "), " + (meta.width || "?") + "x" + (meta.height || "?") + ". Negatives marked: " + (meta.negative_frames || []).length + "."));

    const row = el("div", { class: "controls" });
    const nameIn = el("input", { type: "text", id: "cd-name", value: meta.name });
    const notesIn = el("input", { type: "text", id: "cd-notes", value: meta.notes || "" });
    const tagsIn = el("input", { type: "text", id: "cd-tags", value: (meta.tags || []).join(", ") });
    row.appendChild(el("div", { class: "field" })).appendChild(el("label", { for: "cd-name" }, "Name"));
    row.lastChild.appendChild(nameIn);
    row.appendChild(el("div", { class: "field" })).appendChild(el("label", { for: "cd-notes" }, "Notes"));
    row.lastChild.appendChild(notesIn);
    row.appendChild(el("div", { class: "field" })).appendChild(el("label", { for: "cd-tags" }, "Tags"));
    row.lastChild.appendChild(tagsIn);
    box.appendChild(row);
    const actions = el("div", { class: "controls" });
    actions.appendChild(button("Save details", function () {
      const tags = tagsIn.value.split(",").map(function (t) { return t.trim(); }).filter(Boolean);
      return patchClip(meta.id, { name: nameIn.value.trim(), notes: notesIn.value, tags: tags });
    }));
    actions.appendChild(el("a", { class: "button-link", href: API + "/clips/" + cid + "/download" }, "Download raw clip"));
    actions.appendChild(button("Replay as live source", function () {
      $("lab-source").value = "clip:" + meta.id;
      return startOrApplyFromReplay();
    }));
    actions.appendChild(button("Delete (to trash)", function () { return deleteClip(meta.id); }, "danger"));
    box.appendChild(actions);

    const trimRow = el("div", { class: "controls" });
    const startIn = el("input", { type: "number", min: "0", id: "trim-start", value: "0" });
    const endIn = el("input", { type: "number", min: "1", id: "trim-end", value: String(meta.frames || 1) });
    trimRow.appendChild(el("div", { class: "field" })).appendChild(el("label", { for: "trim-start" }, "Trim start frame"));
    trimRow.lastChild.appendChild(startIn);
    trimRow.appendChild(el("div", { class: "field" })).appendChild(el("label", { for: "trim-end" }, "Trim end frame (exclusive)"));
    trimRow.lastChild.appendChild(endIn);
    trimRow.appendChild(button("Trim to new clip", function () {
      return UI.apiJson(API + "/clips/" + cid + "/trim", jsonOpts("POST", {
        start_frame: parseInt(startIn.value, 10),
        end_frame: parseInt(endIn.value, 10),
      })).then(function (created) {
        alertBox("Trimmed clip saved as '" + created.name + "' (" + created.frames + " frames).", true);
        return loadClips();
      });
    }, "secondary"));
    box.appendChild(trimRow);

    const runRow = el("div", { class: "controls" });
    const profSel = el("select", { id: "run-profile" });
    for (const p of state.profiles) profSel.appendChild(el("option", { value: p.id }, p.name + (p.valid === false ? " (invalid)" : "")));
    runRow.appendChild(el("div", { class: "field" })).appendChild(el("label", { for: "run-profile" }, "Run profile on this clip"));
    runRow.lastChild.appendChild(profSel);
    runRow.appendChild(button("Run and save", function () {
      return UI.apiJson(API + "/clips/" + cid + "/runs", jsonOpts("POST", { profile_id: profSel.value })).then(function () {
        alertBox("Run started. Results appear below when done.", true);
        return pollRuns(meta.id);
      });
    }, "secondary"));
    box.appendChild(runRow);
    box.appendChild(el("div", { id: "run-list" }));
    renderRuns(meta);

    const negRow = el("div", { class: "controls" });
    const negIn = el("input", { type: "text", id: "neg-frames", placeholder: "frame numbers, e.g. 12, 40" });
    negRow.appendChild(el("div", { class: "field" })).appendChild(el("label", { for: "neg-frames" }, "Frames with no leaf here"));
    negRow.lastChild.appendChild(negIn);
    negRow.appendChild(button("Mark", function () {
      const frames = negIn.value.split(",").map(function (t) { return t.trim(); }).filter(Boolean).map(function (t) { return parseInt(t, 10); });
      return UI.apiJson(API + "/clips/" + cid + "/negatives", jsonOpts("POST", { frames: frames })).then(function (res) {
        alertBox("Marked: " + res.negative_frames.join(", "), true);
        return selectClip(meta.id);
      });
    }, "secondary"));
    negRow.appendChild(button("Export negatives", function () {
      return UI.apiJson(API + "/clips/" + cid + "/negatives/export", { method: "POST" }).then(function (res) {
        alertBox("Exported " + res.exported + " hard-negative frames to " + res.dir + ".", true);
      });
    }, "secondary"));
    box.appendChild(negRow);
  }

  function button(label, handler, cls) {
    const btn = el("button", { type: "button", class: cls || "" }, label);
    btn.addEventListener("click", function () {
      Promise.resolve()
        .then(handler)
        .catch(function (err) {
          alertBox(err.message);
        });
    });
    return btn;
  }

  function renderRuns(meta) {
    const list = $("run-list");
    if (!list) return;
    list.innerHTML = "";
    for (const run of meta.runs || []) {
      const line = el("p", { class: "mono" }, run.run_id + " | " + run.status + " | " + run.frames + " frames" + (run.error ? " | " + run.error : ""));
      if (run.status === "done") {
        const base = API + "/clips/" + encodeURIComponent(meta.id) + "/runs/" + encodeURIComponent(run.run_id) + "/";
        line.appendChild(document.createTextNode(" "));
        line.appendChild(el("a", { href: base + "results.jsonl" }, "results.jsonl"));
        line.appendChild(document.createTextNode(" "));
        line.appendChild(el("a", { href: base + "overlay.mp4" }, "overlay.mp4"));
      }
      list.appendChild(line);
    }
  }

  async function pollRuns(clipId) {
    for (let i = 0; i < 120; i++) {
      const meta = await UI.apiJson(API + "/clips/" + encodeURIComponent(clipId));
      state.selectedClip = meta;
      renderRuns(meta);
      const running = (meta.runs || []).some(function (r) { return r.status === "running"; });
      if (!running) return;
      await new Promise(function (resolve) { setTimeout(resolve, 1500); });
    }
  }

  async function patchClip(id, body) {
    await UI.apiJson(API + "/clips/" + encodeURIComponent(id), jsonOpts("PATCH", body));
    alertBox("Saved.", true);
    await selectClip(id);
  }

  async function deleteClip(id) {
    if (!window.confirm("Move this clip to the trash? Undo is available until the next delete.")) return;
    const res = await UI.apiJson(API + "/clips/" + encodeURIComponent(id) + "?confirm=true", { method: "DELETE" });
    state.lastClipTrash = res.trash_id;
    state.selectedClip = null;
    $("clip-detail").classList.add("hidden");
    alertBox("Clip moved to trash. ", true);
    const undo = el("button", { type: "button", class: "secondary" }, "Undo delete");
    undo.addEventListener("click", undoClipDelete);
    $("clip-detail").classList.remove("hidden");
    $("clip-detail").innerHTML = "";
    $("clip-detail").appendChild(undo);
    await loadClips();
  }

  async function undoClipDelete() {
    if (!state.lastClipTrash) return;
    try {
      const restored = await UI.apiJson(API + "/clips/trash/" + encodeURIComponent(state.lastClipTrash) + "/restore", { method: "POST" });
      state.lastClipTrash = null;
      await loadClips();
      await selectClip(restored.id);
      alertBox("Restored.", true);
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function startOrApplyFromReplay() {
    if (state.statusActive) return applyNow();
    return startLive();
  }

  async function startRecording() {
    alertBox("");
    const secondsRaw = $("rec-seconds").value.trim();
    const body = {
      device: $("rec-device").value.trim() || "0",
      name: $("rec-name").value.trim() || null,
      max_seconds: secondsRaw ? parseFloat(secondsRaw) : null,
    };
    try {
      await UI.apiJson(API + "/clips/record/start", jsonOpts("POST", body));
      $("rec-state").textContent = "Recording... press Stop recording to finish.";
      pollRecording().catch(function (err) {
        alertBox(err.message);
      });
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function pollRecording() {
    const st = await UI.apiJson(API + "/clips/recording");
    if (st.recording) {
      setTimeout(pollRecording, 1000);
      return;
    }
    $("rec-state").textContent = st.error ? "Recording failed: " + st.error : "Recording finished (" + (st.stop_reason || "done") + ").";
    await loadClips();
    await loadStorage();
  }

  async function stopRecording() {
    try {
      const res = await UI.apiJson(API + "/clips/record/stop", { method: "POST" });
      if (res.clip) {
        $("rec-state").textContent = "Saved '" + res.clip.name + "' (" + res.clip.frames + " frames).";
      }
      await loadClips();
      await loadStorage();
    } catch (err) {
      alertBox(err.message);
    }
  }

  async function uploadClip(ev) {
    ev.preventDefault();
    const file = $("up-file").files[0];
    if (!file) return alertBox("Choose a video file first.");
    const fd = new FormData();
    fd.append("file", file);
    if ($("up-name").value.trim()) fd.append("name", $("up-name").value.trim());
    try {
      $("rec-state").textContent = "Uploading...";
      const meta = await UI.apiJson(API + "/clips/upload", formOpts("POST", fd));
      $("rec-state").textContent = "Uploaded '" + meta.name + "' (" + meta.frames + " frames).";
      await loadClips();
      await loadStorage();
    } catch (err) {
      $("rec-state").textContent = "";
      alertBox(err.message);
    }
  }

  // ----- init ---------------------------------------------------------------------------------
  async function init() {
    try {
      state.caps = await UI.apiJson(API + "/capabilities");
      const thrInfo = await UI.apiJson(API + "/live/thresholds");
      if (thrInfo && thrInfo.defaults) state.thresholdDefaults = thrInfo.defaults;
      if ($("lab-display-mode") && thrInfo && thrInfo.display_mode) {
        $("lab-display-mode").value = thrInfo.display_mode;
      }
      if ($("lab-show-labels") && thrInfo && thrInfo.show_labels !== undefined) {
        $("lab-show-labels").checked = Boolean(thrInfo.show_labels);
      }
      if ($("lab-show-masks") && thrInfo && thrInfo.show_masks !== undefined) {
        $("lab-show-masks").checked = Boolean(thrInfo.show_masks);
      }
      const settings = await UI.apiJson(API + "/live/settings");
      state.statusActive = Boolean(settings.live && settings.live.active);
      $("lab-source").value = settings.source || "camera:0";
      await loadModels();
      if (settings.model_id && state.models.some(function (m) { return m.id === settings.model_id; })) {
        $("lab-model").value = settings.model_id;
      } else {
        $("lab-model").value = findModelIdForConfig(settings.config || {});
      }
      reloadFormFrom(settings.config || {});
      if (settings.config) {
        state.profileConfigSnapshot = JSON.parse(JSON.stringify(settings.config));
      }
      renderModelRows({});
      setFormDirty(false);
      updateTruthStrip(settings.live || null);
      await loadProfiles();
      await loadStorage();
      await loadClips();
      await loadSnapshots();
      if ($("lab-auto-hold") && settings.live && settings.live.auto_hold_mode) {
        $("lab-auto-hold").value = settings.live.auto_hold_mode;
      }
      if ($("lab-auto-hold-n")) {
        if (settings.live && settings.live.auto_hold_min_streak) {
          $("lab-auto-hold-n").value = String(settings.live.auto_hold_min_streak);
        }
        $("lab-auto-hold-n").disabled = ($("lab-auto-hold") ? $("lab-auto-hold").value : "off") !== "zero_after_n";
      }
    } catch (err) {
      alertBox("Could not load the Lab: " + err.message);
    }
    bind();
    state.statusTimer = setInterval(pollStatus, 1000);
    pollStatus();
  }

  function bind() {
    $("lab-start").addEventListener("click", startLive);
    $("lab-apply").addEventListener("click", applyNow);
    $("lab-hold").addEventListener("click", holdLive);
    $("lab-release").addEventListener("click", releaseLive);
    $("lab-auto-hold").addEventListener("change", applyAutoHold);
    $("lab-auto-hold-n").addEventListener("change", applyAutoHold);
    $("lab-pause").addEventListener("click", pauseLive);
    $("lab-resume").addEventListener("click", resumeLive);
    $("lab-step").addEventListener("click", stepLive);
    $("lab-stop").addEventListener("click", stopLive);
    document.addEventListener("keydown", toggleHoldHotkey);
    $("btn-snap-save").addEventListener("click", function () { saveHeldSnapshot({}); });
    $("btn-snap-neg").addEventListener("click", function () { saveHeldSnapshot({ export_as_negative: true }); });
    $("btn-snap-missed").addEventListener("click", function () { saveHeldSnapshot({ leaf_missed: true }); });
    $("snap-q").addEventListener("input", function () { loadSnapshots().catch(function () {}); });
    $("btn-snap-undo").addEventListener("click", undoSnapshotDelete);
    $("lab-display-mode").addEventListener("change", applyDisplayOptions);
    $("lab-show-labels").addEventListener("change", applyDisplayOptions);
    if ($("lab-show-masks")) $("lab-show-masks").addEventListener("change", applyDisplayOptions);
    $("lab-raw").addEventListener("change", toggleRawOverlay);
    $("btn-thr-reset").addEventListener("click", resetThresholdsToProfile);
    $("btn-thr-save").addEventListener("click", saveThresholdsIntoProfile);
    $("btn-ab-image").addEventListener("click", runAbImage);
    $("btn-ab-clip").addEventListener("click", runAbClip);
    $("lab-model").addEventListener("change", syncConfigFromModelDropdown);
    $("btn-reset-form").addEventListener("click", function () {
      UI.apiJson(API + "/live/settings").then(function (s) { reloadFormFrom(s.config || {}); });
    });
    $("profile-q").addEventListener("input", function () { loadProfiles().catch(function () {}); });
    $("btn-profile-new").addEventListener("click", saveNewProfile);
    $("btn-profile-update").addEventListener("click", updateProfile);
    $("btn-profile-dup").addEventListener("click", duplicateProfile);
    $("btn-profile-delete").addEventListener("click", deleteProfile);
    $("btn-profile-undo").addEventListener("click", undoProfileDelete);
    $("btn-profile-default").addEventListener("click", setDefaultProfile);
    $("profile-import-form").addEventListener("submit", importProfile);
    $("btn-diff").addEventListener("click", diffProfiles);
    $("btn-quota").addEventListener("click", setQuota);
    $("btn-rec-start").addEventListener("click", startRecording);
    $("btn-rec-stop").addEventListener("click", stopRecording);
    $("upload-form").addEventListener("submit", uploadClip);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
