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

  function el(tag, attrs) {
    const n = document.createElement(tag);
    const a = attrs || {};
    Object.keys(a).forEach(function (k) {
      if (k === "className") n.className = a[k];
      else if (k === "text") n.textContent = a[k];
      else if (k === "hidden") n.hidden = !!a[k];
      else n.setAttribute(k, a[k]);
    });
    for (let i = 2; i < arguments.length; i++) {
      const c = arguments[i];
      if (c == null) continue;
      n.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    }
    return n;
  }

  function dtPair(dl, label, value) {
    dl.appendChild(el("dt", { text: label }));
    dl.appendChild(el("dd", { text: value }));
  }

  function render(host, data) {
    const runs = data.runs || [];
    while (host.firstChild) host.removeChild(host.firstChild);
    const wrap = el("div", { className: "trainer-preview" });
    wrap.appendChild(el("p", { className: "muted", text: data.note || "" }));
    const layout = el("div", { className: "trainer-layout" });
    const tableWrap = el("div", { className: "trainer-table-wrap" });
    const table = el("table", { className: "data" });
    const thead = el("thead");
    const hr = el("tr");
    ["Name", "Type", "Model", "Cost", "Time", ""].forEach(function (label) {
      hr.appendChild(el("th", { text: label }));
    });
    thead.appendChild(hr);
    table.appendChild(thead);
    const tbody = el("tbody");
    table.appendChild(tbody);
    tableWrap.appendChild(table);
    const side = el("aside", { className: "trainer-side", hidden: true });
    const sideBody = el("div", { className: "trainer-side-body" });
    side.appendChild(sideBody);
    layout.appendChild(tableWrap);
    layout.appendChild(side);
    wrap.appendChild(layout);

    const dialog = el("dialog", { className: "trainer-dialog" });
    const form = el("form", { method: "dialog", className: "stack" });
    form.appendChild(el("h2", { text: "Approve spend" }));
    const estimateEl = el("p", { className: "estimate" });
    form.appendChild(estimateEl);
    form.appendChild(el("p", { className: "muted", text: "This is a planning estimate, not a quote. Approve moves the run from pending_approval to queued." }));
    const buttons = el("div", { className: "row" });
    buttons.appendChild(el("button", { value: "cancel", className: "sm", text: "Cancel" }));
    buttons.appendChild(el("button", { value: "ok", className: "primary", text: "Approve" }));
    form.appendChild(buttons);
    dialog.appendChild(form);
    wrap.appendChild(dialog);

    let pendingId = "";

    function showSide(run) {
      side.hidden = false;
      while (sideBody.firstChild) sideBody.removeChild(sideBody.firstChild);
      const est = run.estimate || {};
      sideBody.appendChild(el("h3", { text: run.name || run.id || "" }));
      const dl = el("dl");
      dtPair(dl, "Type", run.type || "");
      dtPair(dl, "Base model", run.baseModel || "");
      dtPair(dl, "Dataset", run.datasetId || "");
      dtPair(dl, "Estimate", fmtUsd(est.costUsd ?? run.estimateCostUsd) + " · " + fmtSec(est.seconds ?? run.estimateSeconds));
      dtPair(dl, "Note", est.note || "");
      sideBody.appendChild(dl);
      const btn = el("button", { type: "button", className: "primary approve-btn", text: "Approve spend" });
      btn.onclick = function () { openDialog(run); };
      sideBody.appendChild(btn);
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
      const tr = el("tr");
      const td = el("td", { className: "empty", text: "No runs waiting for approval." });
      td.colSpan = 6;
      tr.appendChild(td);
      tbody.appendChild(tr);
    } else {
      runs.forEach(function (run) {
        const tr = el("tr");
        const est = run.estimate || {};
        const nameTd = el("td");
        nameTd.appendChild(el("strong", { text: run.name || run.id || "" }));
        tr.appendChild(nameTd);
        tr.appendChild(el("td", { text: run.type || "" }));
        tr.appendChild(el("td", { text: run.baseModel || "" }));
        tr.appendChild(el("td", { text: fmtUsd(est.costUsd ?? run.estimateCostUsd) }));
        tr.appendChild(el("td", { text: fmtSec(est.seconds ?? run.estimateSeconds) }));
        const tdBtn = el("td");
        const btn = el("button", { type: "button", className: "sm", text: "Approve" });
        tdBtn.appendChild(btn);
        tr.appendChild(tdBtn);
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
