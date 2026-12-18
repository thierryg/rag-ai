/* local-rag — admin UI: status, collections, reindexing, configuration. */
"use strict";

(() => {
  const { el, api } = LR;
  const $ = (id) => document.getElementById(id);
  const adm = (path, opts = {}) => api(path, Object.assign({ kind: "admin" }, opts));
  let pollTimer = null;

  function setConn(text, kind) { $("conn").textContent = text; $("conn").className = "pill " + (kind || ""); }

  function showLogin(message) {
    $("panels").hidden = true;
    $("login").hidden = false;
    $("login-error").textContent = message || "";
    setConn("signed out", "warn");
    $("admin-token").focus();
  }

  function badge(ok, yes, no) { return el("span", { class: "badge " + (ok ? "ok" : "err"), text: ok ? yes : no }); }

  function card(title, status, rows) {
    const dl = el("dl");
    for (const [k, v] of rows) {
      if (v === undefined || v === null || v === "") continue;
      dl.append(el("dt", { text: k }), el("dd", {}, v));
    }
    return el("article", { class: "card stat" }, el("div", { class: "card-head" }, el("h3", { text: title }), status), dl);
  }

  function componentCard(title, c) {
    if (!c.enabled) return card(title, el("span", { class: "badge off", text: "disabled" }),
                                [["Model", c.model], ["URL", c.base_url]]);
    return card(title, badge(c.reachable, "reachable", "unreachable"), [
      ["Model", c.model], ["URL", c.base_url],
      ["Latency", c.latency_s !== undefined ? c.latency_s + " s" : null],
      ["Error", c.error], ["Warning", c.warning]]);
  }

  function renderStatus(st) {
    const cards = $("cards");
    const totalChunks = st.collections.reduce((a, c) => a + (c.chunks || 0), 0);
    cards.replaceChildren(
      card("Index", badge(st.ready.index, "ready", "unavailable"), [
        ["Version", st.version], ["Collections", String(st.collections.filter((c) => c.indexed).length)],
        ["Chunks", LR.formatNumber(totalChunks)], ["Uptime", Math.round(st.uptime_s) + " s"],
        ["Retrieval", (st.retrieval && st.retrieval.mode) || null]]),
      componentCard("LLM", st.llm),
      componentCard("Embeddings", st.embeddings),
      componentCard("Reranker", st.rerank));

    const models = $("models");
    models.replaceChildren();
    if (!st.llm.models || !st.llm.models.length) {
      models.append(el("li", { class: "muted", text: st.llm.reachable ? "No model listed." : "LLM server unreachable." }));
    }
    for (const m of st.llm.models || []) {
      models.append(el("li", {}, el("span", { class: "mono", text: m }),
        m === st.llm.model ? el("span", { class: "badge ok", text: "configured" }) : null));
    }

    const tbody = document.querySelector("#coll-table tbody");
    tbody.replaceChildren();
    if (!st.collections.length) {
      tbody.append(el("tr", {}, el("td", { colspan: "6", class: "muted", text: "No collection." })));
    }
    const running = new Set(st.jobs.filter((j) => j.state === "queued" || j.state === "running").map((j) => j.collection));
    for (const c of st.collections) {
      const busy = running.has(c.name);
      tbody.append(el("tr", {},
        el("th", { scope: "row" }, c.name, c.indexed ? null : el("span", { class: "badge off", text: "not indexed" })),
        el("td", { class: "num", text: LR.formatNumber(c.files) }),
        el("td", { class: "num", text: LR.formatNumber(c.chunks) }),
        el("td", { text: (c.groups || []).join(", ") }),
        el("td", { class: "mono path-cell", title: c.root || "", text: c.root || "—" }),
        el("td", {}, el("button", { type: "button", class: "small", disabled: busy || !c.root,
                                     "aria-label": "Reindex " + c.name,
                                     onclick: () => reindex(c.name) }, busy ? "Running…" : "Reindex"))));
    }
    renderJobs(st.jobs);
    if (running.size && !pollTimer) pollTimer = setTimeout(() => { pollTimer = null; refresh(); }, 2000);
  }

  function renderJobs(jobs) {
    const ul = $("jobs");
    ul.replaceChildren();
    if (!jobs.length) { ul.append(el("li", { class: "muted", text: "No job since startup." })); return; }
    for (const j of jobs) {
      const when = new Date((j.finished || j.started || j.created) * 1000).toLocaleTimeString("en-US");
      let detail = "";
      if (j.report) detail = j.report.indexed + " indexed, " + j.report.unchanged + " unchanged, " + j.report.chunks + " chunks";
      if (j.error) detail = j.error;
      ul.append(el("li", {}, el("span", { class: "badge " + ({ done: "ok", error: "err" }[j.state] || "off"), text: j.state }),
        " ", el("strong", { text: j.collection }), " ", el("span", { class: "muted", text: when + (detail ? " — " + detail : "") })));
    }
  }

  async function reindex(name) {
    try {
      await adm("/api/v1/admin/index", { method: "POST", body: { collection: name } });
    } catch (err) {
      alertResult([{ level: "err", text: "Reindexing rejected: " + err.message }]);
    }
    refresh();
  }

  function alertResult(items) {
    const box = $("cfg-result");
    box.replaceChildren(...items.map((i) => el("p", { class: i.level === "err" ? "error-text" : i.level === "warn" ? "warn-text" : "ok-text", text: i.text })));
  }

  async function loadConfig() {
    const cfg = await adm("/api/v1/admin/config");
    $("cfg-editor").value = cfg.toml;
    $("cfg-path").textContent = cfg.path ? cfg.path + (cfg.writable ? "" : " (read-only)") :
      (cfg.source ? cfg.source + " (read-only)" : "no file");
    $("cfg-save").disabled = !cfg.writable;
    if (!cfg.writable && cfg.reason) alertResult([{ level: "warn", text: cfg.reason }]);
  }

  async function submitConfig(dry) {
    const text = $("cfg-editor").value;
    try {
      const res = await adm("/api/v1/admin/config" + (dry ? "?dry_run=1" : ""), { method: "PUT", text });
      const items = [{ level: "ok", text: dry ? "Configuration is valid." :
        "Saved to " + res.path + (res.backup ? " (backup: " + res.backup + ")" : "") +
        ". Restart the service to apply it." }];
      for (const w of res.warnings || []) items.push({ level: "warn", text: "Warning: " + w });
      alertResult(items);
    } catch (err) {
      const items = [{ level: "err", text: err.message }];
      const d = err.details || {};
      for (const e of d.errors || []) items.push({ level: "err", text: "• " + e });
      for (const w of d.warnings || []) items.push({ level: "warn", text: "Warning: " + w });
      alertResult(items);
      if (err.status === 401) showLogin("Token rejected.");
    }
  }

  async function refresh() {
    if (!LR.getToken("admin")) { showLogin(); return; }
    try {
      const st = await adm("/api/v1/admin/status");
      $("login").hidden = true;
      $("panels").hidden = false;
      setConn("connected", "ok");
      renderStatus(st);
    } catch (err) {
      if (err.status === 401 || err.status === 403) { showLogin(err.message); return; }
      setConn("erreur", "err");
    }
  }

  document.addEventListener("DOMContentLoaded", async () => {
    LR.adoptDemoToken("admin");
    window.addEventListener("hashchange", () => {
      LR.adoptDemoToken("admin");
      refresh().then(() => { if (!$("panels").hidden) loadConfig().catch(() => {}); });
    });
    $("login-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      LR.setToken("admin", $("admin-token").value.trim());
      $("admin-token").value = "";
      await refresh();
      if (!$("panels").hidden) loadConfig().catch(() => {});
    });
    $("logout").addEventListener("click", () => { LR.setToken("admin", ""); showLogin(); });
    $("refresh").addEventListener("click", () => { refresh(); loadConfig().catch(() => {}); });
    $("cfg-validate").addEventListener("click", () => submitConfig(true));
    $("cfg-save").addEventListener("click", () => submitConfig(false));
    await refresh();
    if (!$("panels").hidden) loadConfig().catch((err) => alertResult([{ level: "err", text: err.message }]));
  });
})();
