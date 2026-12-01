/* Sortable leaderboard, stage filter, PR/reliability plots, and failure gallery viewer */
(function () {
  "use strict";

  const UI = window.LeafbotUI;
  let allRows = [];
  let sortKey = "map_50";
  let sortAsc = false;

  function renderTable() {
    const tbody = document.getElementById("lb-body");
    if (!allRows.length) {
      tbody.innerHTML = '<tr><td colspan="9" class="muted">No validated evaluation runs found under runs/eval/.</td></tr>';
      return;
    }
    const sorted = allRows.slice().sort(function (a, b) {
      const va = a[sortKey];
      const vb = b[sortKey];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "number" && typeof vb === "number") {
        return sortAsc ? va - vb : vb - va;
      }
      return sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
    });

    tbody.innerHTML = sorted.map(function (r) {
      const fpi = r.fp_per_image != null ? Number(r.fp_per_image).toFixed(3) : "-";
      const fps = r.fps != null ? Number(r.fps).toFixed(1) : "-";
      return (
        "<tr>" +
        '<td class="mono">' + UI.escapeHtml(r.run_name) + "</td>" +
        '<td><span class="badge info">' + UI.escapeHtml(r.stage || "-") + "</span></td>" +
        "<td>" + UI.escapeHtml(r.backend) + "</td>" +
        "<td>" + UI.escapeHtml(r.dataset_version) + "</td>" +
        '<td class="mono">' + Number(r.map_50 || 0).toFixed(4) + "</td>" +
        '<td class="mono">' + Number(r.map_50_95 || 0).toFixed(4) + "</td>" +
        '<td class="mono">' + UI.escapeHtml(fpi) + "</td>" +
        '<td class="mono">' + UI.escapeHtml(fps) + "</td>" +
        '<td><button type="button" class="secondary btn-inspect" data-run="' + UI.escapeHtml(r.run_id) + '">Inspect</button></td>' +
        "</tr>"
      );
    }).join("");

    tbody.querySelectorAll(".btn-inspect").forEach(function (btn) {
      btn.addEventListener("click", function () {
        inspectRun(btn.getAttribute("data-run"));
      });
    });
  }

  async function inspectRun(runId) {
    UI.showBanner("lb-alert", "");
    try {
      const detail = await UI.apiJson("/api/runs/" + encodeURIComponent(runId));
      document.getElementById("lb-detail").classList.remove("hidden");
      document.getElementById("lb-detail-id").textContent = detail.run_id;

      const plotsEl = document.getElementById("lb-plots");
      const plotKeys = Object.keys(detail.plots || {});
      if (plotKeys.length === 0) {
        plotsEl.innerHTML = '<div class="muted">No plots saved for this run.</div>';
      } else {
        plotsEl.innerHTML = plotKeys.map(function (k) {
          return '<div><div class="muted">' + UI.escapeHtml(k) + '</div><img src="' +
            UI.escapeHtml(detail.plots[k]) + '" alt="' + UI.escapeHtml(k) + '" style="max-width:100%;border-radius:6px;"></div>';
        }).join("");
      }

      const galEl = document.getElementById("lb-gallery");
      const items = detail.gallery || [];
      if (items.length === 0) {
        galEl.innerHTML = '<div class="muted">No failure gallery images found.</div>';
      } else {
        galEl.innerHTML = items.filter(function (i) { return Boolean(i.url); }).map(function (i) {
          return '<div><img src="' + UI.escapeHtml(i.url) + '" alt="Failure sample"><div class="muted mono">' +
            UI.escapeHtml(i.kind || "") + "</div></div>";
        }).join("");
      }
    } catch (err) {
      UI.showBanner("lb-alert", err.message);
    }
  }

  async function loadLeaderboard() {
    UI.showBanner("lb-alert", "");
    const stage = document.getElementById("lb-stage").value;
    const url = stage ? ("/api/leaderboard?stage=" + encodeURIComponent(stage)) : "/api/leaderboard";
    try {
      const data = await UI.apiJson(url);
      allRows = data.rows || [];
      renderTable();
    } catch (err) {
      UI.showBanner("lb-alert", err.message);
    }
  }

  function init() {
    document.querySelectorAll("th[data-sort]").forEach(function (th) {
      th.addEventListener("click", function () {
        const key = th.getAttribute("data-sort");
        if (sortKey === key) {
          sortAsc = !sortAsc;
        } else {
          sortKey = key;
          sortAsc = false;
        }
        renderTable();
      });
    });
    document.getElementById("lb-stage").addEventListener("change", loadLeaderboard);
    document.getElementById("btn-lb-refresh").addEventListener("click", loadLeaderboard);
    loadLeaderboard();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
