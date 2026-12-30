/* Enhances the core panel Training preview plugin with a table, side panel, and approve-spend dialog. */
(function () {
  const KIND = "trainer-preview";

  function panelBase() {
    const href = document.querySelector("base[href]")?.getAttribute("href");
    if (href != null) return new URL(href, location.href).pathname.replace(/\/+$/, "");
    return "/admin";
  }

  function isPreviewPath() {
    return /\/p\/preview\/?$/.test(location.pathname);
  }

  async function csrfToken() {
    const res = await fetch(panelBase() + "/api/auth/me", { credentials: "same-origin" });
    if (!res.ok) return "";
    const me = await res.json();
    return me.csrf || (me.user && me.csrf) || me.csrf || "";
  }

  async function approve(runId) {
    const csrf = await csrfToken();
    const res = await fetch(panelBase() + "/api/modules/trainer/trainer/runs-approve", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
      body: JSON.stringify({ runId: runId }),
    });
    const data = await res.json().catch(function () { return {}; });
    if (!res.ok) throw new Error((data.error && data.error.message) || res.statusText);
    return data;
  }

  function fmtUsd(n) {
    const v = Number(n || 0);
    return "$" + v.toFixed(2);
  }
  function fmtSec(n) {
    const s = Number(n || 0);
    if (s < 60) return s + "s";
    return Math.round(s / 60) + " min";
  }

  function render(host, data) {
    const runs = data.runs || [];
    host.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.className = "trainer-preview";
    wrap.innerHTML =
      '<p class="muted">' + (data.note || "") + "</p>" +
      '<div class="trainer-layout">' +
      '<div class="trainer-table-wrap"><table class="data"><thead><tr>' +
      "<th>Name</th><th>Type</th><th>Model</th><th>Cost</th><th>Time</th><th></th>" +
      "</tr></thead><tbody></tbody></table></div>" +
      '<aside class="trainer-side" hidden><div class="trainer-side-body"></div></aside>' +
      "</div>" +
      '<dialog class="trainer-dialog"><form method="dialog" class="stack">' +
      "<h2>Approve spend</h2>" +
      '<p class="estimate"></p>' +
      "<p class=\"muted\">This is a planning estimate, not a quote. Approve moves the run from pending_approval to queued.</p>" +
      '<div class="row">' +
      '<button value="cancel" class="sm">Cancel</button>' +
      '<button value="ok" class="primary">Approve</button>' +
      "</div></form></dialog>";
    const tbody = wrap.querySelector("tbody");
    const side = wrap.querySelector(".trainer-side");
    const sideBody = wrap.querySelector(".trainer-side-body");
    const dialog = wrap.querySelector("dialog");
    const estimateEl = wrap.querySelector(".estimate");
    let pendingId = "";

    function showSide(run) {
      side.hidden = false;
      const est = run.estimate || {};
      sideBody.innerHTML =
        "<h3>" + (run.name || run.id) + "</h3>" +
        "<dl>" +
        "<dt>Type</dt><dd>" + (run.type || "") + "</dd>" +
        "<dt>Base model</dt><dd>" + (run.baseModel || "") + "</dd>" +
        "<dt>Dataset</dt><dd>" + (run.datasetId || "") + "</dd>" +
        "<dt>Estimate</dt><dd>" + fmtUsd(est.costUsd ?? run.estimateCostUsd) + " · " + fmtSec(est.seconds ?? run.estimateSeconds) + "</dd>" +
        "<dt>Note</dt><dd>" + (est.note || "") + "</dd>" +
        "</dl>" +
        '<button type="button" class="primary approve-btn">Approve spend</button>';
      sideBody.querySelector(".approve-btn").onclick = function () { openDialog(run); };
    }

    function openDialog(run) {
      pendingId = run.id;
      const est = run.estimate || {};
      estimateEl.textContent =
        (run.name || run.id) + ": " + fmtUsd(est.costUsd ?? run.estimateCostUsd) +
        " and about " + fmtSec(est.seconds ?? run.estimateSeconds) +
        (est.requiresGpu ? " on GPU." : " on CPU.");
      if (typeof dialog.showModal === "function") dialog.showModal();
    }

    dialog.addEventListener("close", function () {
      if (dialog.returnValue !== "ok" || !pendingId) return;
      approve(pendingId)
        .then(function () { location.reload(); })
        .catch(function (e) { alert(e.message); });
    });

    if (!runs.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty">No runs waiting for approval.</td></tr>';
    } else {
      runs.forEach(function (run) {
        const tr = document.createElement("tr");
        const est = run.estimate || {};
        tr.innerHTML =
          "<td><strong>" + (run.name || run.id) + "</strong></td>" +
          "<td>" + (run.type || "") + "</td>" +
          "<td>" + (run.baseModel || "") + "</td>" +
          "<td>" + fmtUsd(est.costUsd ?? run.estimateCostUsd) + "</td>" +
          "<td>" + fmtSec(est.seconds ?? run.estimateSeconds) + "</td>" +
          '<td><button type="button" class="sm">Approve</button></td>';
        tr.addEventListener("click", function (ev) {
          if (ev.target.tagName === "BUTTON") {
            ev.stopPropagation();
            openDialog(run);
            return;
          }
          showSide(run);
        });
        tbody.appendChild(tr);
      });
    }
    host.appendChild(wrap);
  }

  function enhance() {
    if (!isPreviewPath()) return;
    const pre = document.querySelector(".card-body pre, section.card pre");
    if (!pre) return;
    let data;
    try { data = JSON.parse(pre.textContent); } catch (e) { return; }
    if (!data || data.kind !== KIND) return;
    const host = pre.closest(".card") || pre.parentElement;
    if (host.dataset.trainerEnhanced) return;
    host.dataset.trainerEnhanced = "1";
    render(host, data);
  }

  const style = document.createElement("style");
  style.textContent =
    ".trainer-layout{display:flex;gap:16px;align-items:flex-start}" +
    ".trainer-table-wrap{flex:1;min-width:0}" +
    ".trainer-side{width:min(320px,100%);border:1px solid var(--border);border-radius:var(--radius);padding:16px;background:var(--card)}" +
    ".trainer-dialog{border:1px solid var(--border);border-radius:var(--radius);padding:20px;max-width:420px;background:var(--card);color:var(--foreground)}" +
    ".trainer-preview .muted{color:var(--muted-foreground)}" +
    "@media(max-width:720px){.trainer-layout{flex-direction:column}.trainer-side{width:100%}}";
  document.head.appendChild(style);

  const obs = new MutationObserver(enhance);
  obs.observe(document.documentElement, { childList: true, subtree: true });
  enhance();
})();
