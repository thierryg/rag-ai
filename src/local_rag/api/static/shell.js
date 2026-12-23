/* local-rag — admin shell: layout, dock, notification bar and center, status bar,
 * live data (polling + Server-Sent Events). Applications register through
 * Shell.register() (see admin.js).
 *
 * Security rules (same as common.js): DOM built with createElement/textContent only,
 * no innerHTML, no inline style attribute (CSSOM custom properties only), admin token
 * in sessionStorage.
 */
"use strict";

const Shell = (() => {
  const { el } = LR;
  const $ = (id) => document.getElementById(id);
  const SVG = "http://www.w3.org/2000/svg";
  const LAYOUT_KEY = "localrag.shell.layout";
  const NOTIF_KEY = "localrag.shell.notifications";
  const THEME_KEY = "localrag.shell.theme";
  const PAGE_LOADED = Date.now();
  const MAX_NOTIFS = 200;

  // -- icons (original line drawings, 24x24, stroked with currentColor) ----------------
  const ICONS = {
    info: ["M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18z", "M12 11v5", "M12 7.5v.5"],
    dashboard: ["M4 4h7v7H4z", "M13 4h7v4h-7z", "M13 10h7v10h-7z", "M4 13h7v7H4z"],
    sources: ["M3 7.5A2.5 2.5 0 0 1 5.5 5H9l2 2h7.5A2.5 2.5 0 0 1 21 9.5v8a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 2.5 0 0 1 3 17.5z",
              "M12 10.5v6", "M9 13.5h6"],
    index: ["M12 3l9 4.5-9 4.5-9-4.5z", "M3 12l9 4.5 9-4.5", "M3 16.5L12 21l9-4.5"],
    search: ["M4 5h11a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2H9l-4 3v-3H4a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2z",
             "M17.5 11.5a3.5 3.5 0 1 1 0 7a3.5 3.5 0 1 1 0-7z", "M20 18l2 2"],
    models: ["M7 7h10v10H7z", "M10 10h4v4h-4z", "M9.5 3v4", "M14.5 3v4", "M9.5 17v4", "M14.5 17v4",
             "M3 9.5h4", "M3 14.5h4", "M17 9.5h4", "M17 14.5h4"],
    config: ["M4 6h9", "M17 6h3", "M4 12h3", "M11 12h9", "M4 18h11", "M19 18h1",
             "M15 4v4", "M9 10v4", "M17 16v4"],
    watcher: ["M2 12s3.6-6.5 10-6.5S22 12 22 12s-3.6 6.5-10 6.5S2 12 2 12z", "M12 9a3 3 0 1 1 0 6a3 3 0 1 1 0-6z"],
    security: ["M12 3l8 3v5.5c0 4.8-3.3 8.3-8 9.5-4.7-1.2-8-4.7-8-9.5V6z", "M8.5 12l2.5 2.5 4.5-5"],
    bell: ["M6 16.5V11a6 6 0 0 1 12 0v5.5l1.5 1.5h-15z", "M10 20.5a2 2 0 0 0 4 0"],
    theme: ["M12 3a9 9 0 1 1 0 18a9 9 0 1 1 0-18z", "M12 3v18", "M12 7.5h5.5", "M12 12h8", "M12 16.5h5.5"],
    logout: ["M14 4h4a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-4", "M10 8l-4 4 4 4", "M6 12h10"],
    close: ["M6.5 6.5l11 11", "M17.5 6.5l-11 11"],
    split: ["M4 5h16v14H4z", "M12 5v14"],
    refresh: ["M19.5 12a7.5 7.5 0 1 1-2.2-5.3", "M19.5 4v4.5H15"],
    folder: ["M3 7.5A2.5 2.5 0 0 1 5.5 5H9l2 2h7.5A2.5 2.5 0 0 1 21 9.5v8a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 2.5 0 0 1 3 17.5z"],
    up: ["M12 19V5", "M6 11l6-6 6 6"],
    plus: ["M12 5v14", "M5 12h14"],
    lock: ["M7.5 11V8a4.5 4.5 0 0 1 9 0v3", "M5.5 11h13v9h-13z"],
    jobs: ["M4 6h16", "M4 12h10", "M4 18h7", "M17 15l2 2 3-4"],
    llm: ["M5 5h14v10H9l-4 4z", "M9 9h6", "M9 12h3"],
    api: ["M8 7l-5 5 5 5", "M16 7l5 5-5 5", "M13.5 5l-3 14"],
  };

  function icon(name, cls) {
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");
    svg.setAttribute("class", "icon" + (cls ? " " + cls : ""));
    for (const d of ICONS[name] || ICONS.dashboard) {
      const p = document.createElementNS(SVG, "path");
      p.setAttribute("d", d);
      svg.append(p);
    }
    return svg;
  }

  function hydrateIcons(root) {
    for (const span of (root || document).querySelectorAll("[data-icon]")) {
      if (!span.firstChild) span.append(icon(span.getAttribute("data-icon")));
    }
  }

  // -- small UI helpers shared by the applications ----------------------------------------
  const ui = {
    badge(kind, text, title) { return el("span", { class: "badge " + kind, text, title }); },
    dot(kind) { return el("span", { class: "dot " + kind, "aria-hidden": "true" }); },
    skeleton(lines = 3, cls = "") {
      const box = el("div", { class: "skeleton-box " + cls, "aria-busy": "true", "aria-label": "Loading" });
      for (let i = 0; i < lines; i++) box.append(el("div", { class: "skeleton-line" }));
      return box;
    },
    empty(title, text, action) {
      return el("div", { class: "state empty-state" }, el("p", { class: "state-title", text: title }),
                text ? el("p", { class: "muted", text }) : null, action || null);
    },
    error(err, retry) {
      return el("div", { class: "state error-state", role: "alert" },
        el("p", { class: "state-title", text: "Could not load this panel" }),
        el("p", { class: "muted", text: (err && err.message) || String(err) }),
        retry ? el("button", { type: "button", class: "ghost small", onclick: retry }, "Retry") : null);
    },
    section(title, ...children) {
      return el("section", { class: "panel" }, el("h3", { class: "panel-title", text: title }), ...children);
    },
    kv(rows) {
      const dl = el("dl", { class: "kv" });
      for (const [k, v] of rows) {
        if (v === undefined || v === null || v === "") continue;
        dl.append(el("dt", { text: k }), el("dd", {}, v));
      }
      return dl;
    },
    time(ts) {
      return ts ? el("time", { datetime: LR.isoTime(ts), title: LR.isoTime(ts), text: LR.relTime(ts) })
                : el("span", { class: "muted", text: "never" });
    },
    /* Inline SVG sparkline of numeric values (last 60 points). */
    sparkline(values, label) {
      const w = 120, h = 32, pad = 2;
      const svg = document.createElementNS(SVG, "svg");
      svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
      svg.setAttribute("class", "spark");
      svg.setAttribute("role", "img");
      svg.setAttribute("aria-label", label);
      const pts = values.slice(-60);
      if (pts.length < 2) {
        const base = document.createElementNS(SVG, "path");
        base.setAttribute("d", `M${pad} ${h - pad}H${w - pad}`);
        base.setAttribute("class", "spark-base");
        svg.append(base);
        return svg;
      }
      const max = Math.max(...pts), min = Math.min(...pts);
      const span = max - min || 1;
      const step = (w - 2 * pad) / (pts.length - 1);
      const xy = pts.map((v, i) => [pad + i * step, h - pad - ((v - min) / span) * (h - 2 * pad)]);
      const line = xy.map(([x, y], i) => (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1)).join("");
      const area = document.createElementNS(SVG, "path");
      area.setAttribute("d", line + `L${xy[xy.length - 1][0].toFixed(1)} ${h - pad}L${pad} ${h - pad}Z`);
      area.setAttribute("class", "spark-area");
      const path = document.createElementNS(SVG, "path");
      path.setAttribute("d", line);
      path.setAttribute("class", "spark-line");
      svg.append(area, path);
      return svg;
    },
    table(columns, rows, opts = {}) {
      const thead = el("thead", {}, el("tr", {}, ...columns.map((c) =>
        el("th", { scope: "col", class: c.num ? "num" : (c.cls || "") }, c.sr ? el("span", { class: "sr-only", text: c.label }) : c.label))));
      const tbody = el("tbody");
      for (const r of rows) tbody.append(r);
      return el("div", { class: "table-wrap" }, el("table", { class: opts.cls || "" },
        opts.caption ? el("caption", { class: "sr-only", text: opts.caption }) : null, thead, tbody));
    },
  };

  // -- admin API ---------------------------------------------------------------------------
  const adm = (path, opts = {}) => LR.api(path, Object.assign({ kind: "admin" }, opts)).catch((err) => {
    if (err.status === 401) showLogin("Session expired or token rejected.");
    throw err;
  });

  // -- store and pollers -------------------------------------------------------------------
  const store = {
    data: {}, subs: {},
    on(key, fn) { (this.subs[key] = this.subs[key] || []).push(fn); if (key in this.data) fn(this.data[key]); },
    set(key, value) {
      this.data[key] = value;
      for (const fn of this.subs[key] || []) { try { fn(value); } catch (e) { console.error(e); } }
    },
    get(key) { return this.data[key]; },
  };

  const POLLS = {
    status: { path: "/api/v1/admin/status", every: 15000 },
    sources: { path: "/api/v1/admin/sources", every: 5000 },
    jobs: { path: "/api/v1/admin/index", every: 5000 },
    metrics: { path: "/api/v1/admin/metrics", every: 5000 },
  };
  const timers = {};
  let signedIn = false;

  async function poll(key) {
    clearTimeout(timers[key]);
    const conf = POLLS[key];
    if (!signedIn) return;
    if (document.visibilityState === "visible") {
      try {
        store.set(key, await adm(conf.path));
        store.set(key + ":error", null);
      } catch (err) {
        store.set(key + ":error", err);
      }
    }
    let every = conf.every;
    if (key === "jobs" && (store.get("jobs") || { jobs: [] }).jobs.some((j) => j.state === "running" || j.state === "queued")) every = 2000;
    timers[key] = setTimeout(() => poll(key), every);
  }
  function refresh(...keys) { for (const k of keys.length ? keys : Object.keys(POLLS)) poll(k); }

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && signedIn) refresh();
  });

  // -- applications and layout ---------------------------------------------------------------
  const apps = [];
  const instances = {};
  let layout = loadLayout();

  function register(app) { apps.push(app); }
  const appById = (id) => apps.find((a) => a.id === id);

  function loadLayout() {
    try {
      const l = JSON.parse(sessionStorage.getItem(LAYOUT_KEY) || "null");
      if (l && Array.isArray(l.slots) && l.slots.length) return l;
    } catch (_) { /* default below */ }
    return { slots: [{ tabs: ["dashboard"], active: "dashboard" }], focus: 0, split: 50 };
  }
  function saveLayout() { try { sessionStorage.setItem(LAYOUT_KEY, JSON.stringify(layout)); } catch (_) { /* quota */ } }

  function cleanLayout() {
    layout.slots = layout.slots.map((s) => ({ tabs: s.tabs.filter((t, i) => appById(t) && s.tabs.indexOf(t) === i),
                                              active: s.active }))
                               .filter((s) => s.tabs.length).slice(0, 2);
    if (!layout.slots.length) layout.slots = [{ tabs: ["dashboard"], active: "dashboard" }];
    for (const s of layout.slots) if (!s.tabs.includes(s.active)) s.active = s.tabs[0];
    layout.focus = Math.min(layout.focus || 0, layout.slots.length - 1);
    layout.split = Math.min(80, Math.max(20, Number(layout.split) || 50));
  }

  const mq = { split: window.matchMedia("(min-width: 960px)"), phone: window.matchMedia("(max-width: 600px)") };
  const canSplit = () => mq.split.matches;

  function instance(id) {
    if (!instances[id]) {
      const app = appById(id);
      const root = el("div", { class: "app-root app-" + id });
      instances[id] = { root, api: app.mount(root) || {} };
    }
    return instances[id];
  }

  function open(id, opts = {}) {
    if (!appById(id)) return null;
    const where = layout.slots.findIndex((s) => s.tabs.includes(id));
    if (where >= 0) {
      layout.slots[where].active = id;
      layout.focus = where;
    } else {
      const target = opts.beside && canSplit() ? 1 : layout.focus;
      if (!layout.slots[target]) layout.slots[target] = { tabs: [], active: id };
      layout.slots[target].tabs.push(id);
      layout.slots[target].active = id;
      layout.focus = target;
    }
    render();
    const inst = instance(id);
    if (!opts.noFocus) {
      const h = inst.root.querySelector("h2, [data-autofocus]");
      if (h) { h.setAttribute("tabindex", "-1"); h.focus({ preventScroll: true }); }
    }
    return inst.api;
  }

  function closeTab(slotIndex, id) {
    const slot = layout.slots[slotIndex];
    slot.tabs = slot.tabs.filter((t) => t !== id);
    if (slot.active === id) slot.active = slot.tabs[slot.tabs.length - 1];
    if (!slot.tabs.length) {
      layout.slots.splice(slotIndex, 1);
      if (!layout.slots.length) layout.slots = [{ tabs: ["dashboard"], active: "dashboard" }];
    }
    layout.focus = Math.min(layout.focus, layout.slots.length - 1);
    render();
  }

  function moveBeside(slotIndex, id) {
    const other = slotIndex === 0 ? 1 : 0;
    const slot = layout.slots[slotIndex];
    if (slot.tabs.length < 2 && !layout.slots[other]) return;
    slot.tabs = slot.tabs.filter((t) => t !== id);
    if (slot.active === id) slot.active = slot.tabs[slot.tabs.length - 1];
    if (!layout.slots[other]) layout.slots[other] = { tabs: [], active: id };
    layout.slots[other].tabs.push(id);
    layout.slots[other].active = id;
    if (!slot.tabs.length) layout.slots.splice(slotIndex, 1);
    layout.focus = layout.slots.findIndex((s) => s.tabs.includes(id));
    render();
  }

  function tabStrip(slot, si) {
    const strip = el("div", { class: "pane-tabs", role: "tablist", "aria-label": "Open applications" });
    for (const id of slot.tabs) {
      const app = appById(id);
      const selected = id === slot.active;
      const tab = el("div", { class: "tab" + (selected ? " active" : "") },
        el("button", { type: "button", role: "tab", class: "tab-btn", "aria-selected": selected ? "true" : "false",
                       id: "tab-" + id, "aria-controls": "panel-" + id, tabindex: selected ? "0" : "-1",
                       onclick: () => { slot.active = id; layout.focus = si; render(); },
                       onkeydown: (ev) => tabKeys(ev, slot, si) },
           icon(app.icon, "tab-icon"), el("span", { text: app.title })),
        el("button", { type: "button", class: "tab-close", "aria-label": "Close " + app.title,
                       onclick: () => closeTab(si, id) }, icon("close")));
      strip.append(tab);
    }
    return strip;
  }

  function tabKeys(ev, slot, si) {
    if (ev.key !== "ArrowRight" && ev.key !== "ArrowLeft") return;
    const i = slot.tabs.indexOf(slot.active);
    const next = (i + (ev.key === "ArrowRight" ? 1 : -1) + slot.tabs.length) % slot.tabs.length;
    slot.active = slot.tabs[next];
    layout.focus = si;
    render();
    const btn = $("tab-" + slot.active);
    if (btn) btn.focus();
    ev.preventDefault();
  }

  function render() {
    cleanLayout();
    saveLayout();
    const ws = $("workspace");
    const split = canSplit() && layout.slots.length > 1;
    const visible = split ? layout.slots.map((_, i) => i) : [layout.focus];
    ws.classList.toggle("split", split);
    ws.style.setProperty("--split", layout.split + "%");
    const nodes = [];
    visible.forEach((si, pos) => {
      const slot = layout.slots[si];
      const app = appById(slot.active);
      const inst = instance(slot.active);
      const body = el("div", { class: "pane-body", role: "tabpanel", id: "panel-" + slot.active,
                               "aria-labelledby": "tab-" + slot.active });
      body.append(inst.root);
      const tools = el("div", { class: "pane-tools" },
        canSplit() ? el("button", { type: "button", class: "icon-btn small", onclick: () => moveBeside(si, slot.active),
                                    "aria-label": split ? "Move " + app.title + " to the other side" : "Open " + app.title + " beside",
                                    title: split ? "Move to the other side" : "Open beside" }, icon("split")) : null,
        inst.api.refresh ? el("button", { type: "button", class: "icon-btn small", "aria-label": "Refresh " + app.title,
                                          title: "Refresh", onclick: () => inst.api.refresh() }, icon("refresh")) : null);
      const pane = el("section", { class: "pane" + (si === layout.focus ? " focused" : ""), "aria-label": app.title,
                                   onfocusin: () => { if (layout.focus !== si) { layout.focus = si; markFocus(); } } },
        el("div", { class: "pane-head" }, tabStrip(slot, si), tools), body);
      nodes.push(pane);
      if (split && pos === 0) nodes.push(splitter());
      if (inst.api.show) inst.api.show();
    });
    ws.replaceChildren(...nodes);
    markFocus();
  }

  function markFocus() {
    const slot = layout.slots[layout.focus];
    const app = slot && appById(slot.active);
    $("app-title").textContent = app ? app.title : "";
    document.title = (app ? app.title + " — " : "") + "local-rag admin";
    for (const b of $("dock").querySelectorAll("button[data-app]")) {
      const id = b.getAttribute("data-app");
      const shown = layout.slots.some((s, i) => s.active === id && (canSplit() || i === layout.focus));
      b.classList.toggle("open", layout.slots.some((s) => s.tabs.includes(id)));
      if (shown && slot && slot.active === id) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    }
    document.querySelectorAll(".pane").forEach((p, i) => p.classList.toggle("focused", (canSplit() ? i : layout.focus) === layout.focus));
    saveLayout();
  }

  function splitter() {
    const sep = el("div", { class: "splitter", role: "separator", tabindex: "0", "aria-orientation": "vertical",
                            "aria-label": "Resize panes", "aria-valuemin": "20", "aria-valuemax": "80",
                            "aria-valuenow": String(Math.round(layout.split)) });
    const setSplit = (v) => {
      layout.split = Math.min(80, Math.max(20, v));
      $("workspace").style.setProperty("--split", layout.split + "%");
      sep.setAttribute("aria-valuenow", String(Math.round(layout.split)));
      saveLayout();
    };
    sep.addEventListener("pointerdown", (ev) => {
      sep.setPointerCapture(ev.pointerId);
      const rect = $("workspace").getBoundingClientRect();
      const move = (e) => setSplit(((e.clientX - rect.left) / rect.width) * 100);
      const up = () => { sep.removeEventListener("pointermove", move); sep.removeEventListener("pointerup", up); };
      sep.addEventListener("pointermove", move);
      sep.addEventListener("pointerup", up);
    });
    sep.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowLeft") { setSplit(layout.split - 5); ev.preventDefault(); }
      if (ev.key === "ArrowRight") { setSplit(layout.split + 5); ev.preventDefault(); }
    });
    return sep;
  }

  function buildDock() {
    const dock = $("dock");
    dock.replaceChildren(...apps.map((a, i) => el("button", {
      type: "button", class: "dock-btn", "data-app": a.id,
      "aria-label": a.title + (i < 9 ? " (Alt+" + (i + 1) + ")" : ""), title: a.title + (i < 9 ? "  Alt+" + (i + 1) : ""),
      onclick: () => open(a.id),
    }, icon(a.icon), el("span", { class: "dock-label", text: a.short || a.title }))),
    el("button", { type: "button", class: "dock-btn dock-about", "aria-label": "About local-rag", title: "About local-rag",
                   onclick: openAbout }, icon("info"), el("span", { class: "dock-label", text: "About" })));
  }

  function openAbout() {
    const st = store.get("status");
    $("about-version").textContent = st && st.version ? "v" + st.version : "unknown (sign in first)";
    $("about-uptime").textContent = st && st.uptime_s !== undefined
      ? LR.relTime(Date.now() / 1000 - st.uptime_s).replace(" ago", "").replace("just now", "under 5 s") : "—";
    const cols = st && st.collections ? (Array.isArray(st.collections) ? st.collections.length
                                                                     : Object.keys(st.collections).length) : null;
    $("about-index").textContent = cols === null ? "—" : cols + (cols === 1 ? " collection" : " collections");
    const d = $("about-dialog");
    if (!d.open) d.showModal();
  }

  // -- notifications -------------------------------------------------------------------------
  let notif = loadNotifs();
  function loadNotifs() {
    try {
      const n = JSON.parse(sessionStorage.getItem(NOTIF_KEY) || "null");
      if (n && Array.isArray(n.items)) return n;
    } catch (_) { /* default below */ }
    return { items: [], readUpTo: 0, clearedUpTo: 0, lastId: 0 };
  }
  function saveNotifs() { try { sessionStorage.setItem(NOTIF_KEY, JSON.stringify(notif)); } catch (_) { /* quota */ } }

  function addNotification(ev) {
    if (ev.id <= notif.clearedUpTo || notif.items.some((n) => n.id === ev.id)) return;
    notif.items.unshift(ev);
    notif.items = notif.items.slice(0, MAX_NOTIFS);
    notif.lastId = Math.max(notif.lastId, ev.id);
    saveNotifs();
    renderNotifs();
    if (ev.ts * 1000 >= PAGE_LOADED - 2000) toast(ev);
    store.set("notifications", notif.items);
    if (["index", "sources", "watcher"].includes(ev.source)) refresh("sources", "jobs");
  }

  const LEVEL_LABEL = { info: "Info", success: "Success", warning: "Warning", error: "Error" };

  function notifItem(n, compact) {
    return el("li", { class: "notif " + n.level + (n.id > notif.readUpTo ? " unread" : "") },
      el("span", { class: "notif-mark", "aria-hidden": "true" }),
      el("div", { class: "notif-body" },
        el("p", { class: "notif-title" }, el("span", { class: "sr-only", text: LEVEL_LABEL[n.level] + ": " }), n.title),
        n.message && !compact ? el("p", { class: "notif-msg", text: n.message }) : null,
        el("p", { class: "notif-meta" }, el("span", { text: n.source }), " · ", ui.time(n.ts),
           n.link_app && appById(n.link_app) ? el("button", { type: "button", class: "link-btn",
             onclick: () => { closeCenter(); open(n.link_app); } }, "Open " + appById(n.link_app).title) : null)));
  }

  function renderNotifs() {
    const unread = notif.items.filter((n) => n.id > notif.readUpTo).length;
    const count = $("bell-count");
    count.hidden = unread === 0;
    count.textContent = unread > 99 ? "99+" : String(unread);
    $("bell").setAttribute("aria-label", "Notifications" + (unread ? ", " + unread + " unread" : ""));
    const list = $("nc-list");
    if (!notif.items.length) {
      list.replaceChildren(el("li", { class: "nc-empty" }, ui.empty("You are all caught up",
        "Job, source, watcher and configuration events appear here.")));
      return;
    }
    list.replaceChildren(...notif.items.map((n) => notifItem(n, false)));
  }

  function toast(ev) {
    const box = $("toasts");
    const t = el("div", { class: "toast " + ev.level },
      el("span", { class: "notif-mark", "aria-hidden": "true" }),
      el("div", { class: "toast-body" }, el("p", { class: "notif-title", text: ev.title }),
         ev.message ? el("p", { class: "notif-msg", text: ev.message }) : null),
      el("button", { type: "button", class: "icon-btn small", "aria-label": "Dismiss", onclick: () => t.remove() }, icon("close")));
    box.append(t);
    while (box.children.length > 3) box.firstChild.remove();
    setTimeout(() => t.classList.add("leaving"), ev.level === "error" ? 9000 : 5000);
    setTimeout(() => t.remove(), ev.level === "error" ? 9400 : 5400);
  }
  function localToast(level, title, message) { toast({ level, title, message: message || "", ts: Date.now() / 1000 }); }

  let lastFocus = null;
  function openCenter() {
    lastFocus = document.activeElement;
    $("notif-center").hidden = false;
    requestAnimationFrame(() => $("notif-center").classList.add("open"));
    $("bell").setAttribute("aria-expanded", "true");
    $("nc-close").focus();
  }
  function closeCenter() {
    const nc = $("notif-center");
    if (nc.hidden) return;
    nc.classList.remove("open");
    $("bell").setAttribute("aria-expanded", "false");
    nc.hidden = true;
    if (lastFocus && document.contains(lastFocus)) lastFocus.focus();
  }

  // -- SSE connection ---------------------------------------------------------------------------
  let sseAbort = null;
  function setConn(state, text) {
    const c = $("sb-conn");
    c.className = "sb-item static conn-" + state;
    c.querySelector(".sb-text").textContent = text;
    c.title = "Live notifications: " + text;
  }

  async function connectEvents() {
    if (sseAbort) sseAbort.abort();
    const ctrl = new AbortController();
    sseAbort = ctrl;
    let delay = 1000;
    while (signedIn && !ctrl.signal.aborted) {
      setConn("wait", notif.lastId ? "reconnecting…" : "connecting…");
      try {
        const headers = { Accept: "text/event-stream" };
        if (notif.lastId) headers["Last-Event-ID"] = String(notif.lastId);
        const resp = await LR.api("/api/v1/admin/events", { kind: "admin", raw: true, headers, signal: ctrl.signal });
        setConn("ok", "live");
        delay = 1000;
        for await (const { event, data } of LR.sseEvents(resp, ctrl.signal)) {
          if (event === "notification") addNotification(data);
        }
      } catch (err) {
        if (ctrl.signal.aborted) return;
        if (err.status === 401 || err.status === 403) { showLogin(err.message); return; }
      }
      if (ctrl.signal.aborted) return;
      setConn("err", "reconnecting…");
      await new Promise((r) => setTimeout(r, delay));
      delay = Math.min(delay * 2, 15000);
    }
  }

  // -- status bar -------------------------------------------------------------------------------
  function sbItem(key, iconName, kind, label, value, app, title) {
    return el("button", { type: "button", class: "sb-item " + kind, "data-key": key, title: title || label,
                          onclick: () => open(app) },
      ui.dot(kind), icon(iconName, "sb-icon"), el("span", { class: "sb-label", text: label }),
      value ? el("span", { class: "sb-value", text: value }) : null);
  }

  function renderStatusBar() {
    const st = store.get("status"), src = store.get("sources"), jobs = (store.get("jobs") || { jobs: [] }).jobs;
    const stErr = store.get("status:error");
    const items = [];
    if (!st && !stErr) {
      items.push(el("span", { class: "sb-item static" }, el("span", { class: "skeleton-line sb-skel" })));
    } else {
      items.push(sbItem("api", "api", stErr ? "err" : "ok", "API", stErr ? "error" : "ok", "dashboard",
                        stErr ? "API error: " + stErr.message : "HTTP API reachable"));
      if (st) {
        const llm = st.llm || {};
        items.push(sbItem("llm", "llm", llm.reachable ? (llm.warning ? "warn" : "ok") : "err", "LLM",
          (llm.model || "?") + (llm.reachable && llm.latency_s !== undefined ? " · " + Math.round(llm.latency_s * 1000) + " ms" : llm.reachable ? "" : " · down"),
          "models", llm.error || llm.warning || "LLM server " + (llm.base_url || "")));
        for (const [key, label, c] of [["embeddings", "Embeddings", st.embeddings], ["rerank", "Reranker", st.rerank]]) {
          const kind = !c || !c.enabled ? "off" : c.reachable ? "ok" : "err";
          items.push(sbItem(key, "models", kind, label, !c || !c.enabled ? "off" : c.reachable ? "ok" : "down", "models",
                            c && c.error ? c.error : label));
        }
      }
    }
    if (src) {
      const w = src.watch || {};
      const rows = src.sources || [];
      const pending = rows.reduce((a, r) => a + ((r.watcher && r.watcher.pending) || 0), 0);
      const modes = [...new Set(rows.map((r) => r.watcher && r.watcher.mode).filter(Boolean))];
      items.push(sbItem("watch", "watcher", w.up ? (modes.includes("poll") || modes.includes("error") ? "warn" : "ok") : "err",
        "Watcher", w.up ? (modes.join("/") || "idle") + (pending ? " · " + pending + " pending" : "") : "down", "watcher",
        w.up ? "Heartbeat " + w.age_s + " s ago" : "Watcher not running: " + (w.reason || "")));
      const indexed = rows.filter((r) => r.index && r.index.indexed);
      const chunks = indexed.reduce((a, r) => a + r.index.chunks, 0);
      const last = Math.max(0, ...rows.map((r) => (r.index && r.index.last_indexed_at) || 0));
      items.push(sbItem("index", "index", indexed.length ? "ok" : "off", "Index",
        indexed.length + " coll · " + LR.formatNumber(chunks) + " chunks" + (last ? " · " + LR.relTime(last) : ""), "index"));
    }
    const running = jobs.filter((j) => j.state === "running" || j.state === "queued");
    const jobItem = sbItem("jobs", "jobs", running.length ? "busy" : "off", "Jobs",
                           running.length ? running.map((j) => j.collection).join(", ") : "idle", "index",
                           running.length ? running.length + " indexing job(s) in progress" : "No indexing job running");
    if (running.length) jobItem.append(el("span", { class: "progress", role: "progressbar", "aria-label": "Indexing in progress" },
                                          el("span", { class: "progress-bar" })));
    items.push(jobItem);
    $("sb-items").replaceChildren(...items);
    if (st) $("sb-version").textContent = "v" + st.version;
  }

  // -- authentication -----------------------------------------------------------------------------
  function showLogin(message) {
    signedIn = false;
    if (sseAbort) sseAbort.abort();
    for (const t of Object.values(timers)) clearTimeout(t);
    $("login").hidden = false;
    $("login-error").textContent = message || "";
    setConn("err", "signed out");
    $("admin-token").focus();
  }

  async function signIn() {
    if (!LR.getToken("admin")) { showLogin(); return; }
    try {
      const st = await LR.api("/api/v1/admin/status", { kind: "admin" });
      store.set("status", st);
    } catch (err) {
      if (err.status === 401 || err.status === 403) { showLogin(err.status === 401 ? "Token rejected." : err.message); return; }
      store.set("status:error", err);
    }
    $("login").hidden = true;
    signedIn = true;
    refresh();
    connectEvents();
  }

  // -- theme and clock ------------------------------------------------------------------------------
  function applyTheme(mode) {
    if (mode === "light" || mode === "dark") document.documentElement.setAttribute("data-theme", mode);
    else document.documentElement.removeAttribute("data-theme");
  }
  function currentTheme() {
    const t = document.documentElement.getAttribute("data-theme");
    if (t) return t;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function tick() {
    const now = new Date();
    const c = $("clock");
    c.textContent = now.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
    c.setAttribute("datetime", now.toISOString());
    c.title = now.toLocaleString("en-US");
  }

  // -- startup -----------------------------------------------------------------------------------------
  function start() {
    try { applyTheme(sessionStorage.getItem(THEME_KEY)); } catch (_) { /* ignore */ }
    hydrateIcons();
    buildDock();
    render();
    renderNotifs();
    tick();
    setInterval(tick, 15000);
    store.on("status", renderStatusBar);
    store.on("status:error", renderStatusBar);
    store.on("sources", renderStatusBar);
    store.on("jobs", renderStatusBar);
    renderStatusBar();

    $("theme").addEventListener("click", () => {
      const next = currentTheme() === "dark" ? "light" : "dark";
      applyTheme(next);
      try { sessionStorage.setItem(THEME_KEY, next); } catch (_) { /* ignore */ }
      $("theme").setAttribute("aria-label", "Switch to " + (next === "dark" ? "light" : "dark") + " theme");
    });
    $("logout").addEventListener("click", () => { LR.setToken("admin", ""); showLogin("Signed out."); });
    $("brand-btn").addEventListener("click", openAbout);
    $("bell").addEventListener("click", () => ($("notif-center").hidden ? openCenter() : closeCenter()));
    $("nc-close").addEventListener("click", closeCenter);
    $("nc-read").addEventListener("click", () => { notif.readUpTo = notif.lastId; saveNotifs(); renderNotifs(); });
    $("nc-clear").addEventListener("click", () => {
      notif.clearedUpTo = notif.lastId; notif.readUpTo = notif.lastId; notif.items = []; saveNotifs(); renderNotifs();
      store.set("notifications", []);
    });
    $("global-search").addEventListener("submit", (ev) => {
      ev.preventDefault();
      const q = $("global-q").value.trim();
      if (!q) return;
      const api = open("search", { noFocus: true });
      if (api && api.search) api.search(q);
    });
    $("login-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      LR.setToken("admin", $("admin-token").value.trim());
      $("admin-token").value = "";
      signIn();
    });
    for (const dlg of document.querySelectorAll("dialog")) {
      dlg.addEventListener("click", (ev) => { if (ev.target.closest("[data-close]")) dlg.close(); });
    }
    document.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault(); $("global-q").focus(); $("global-q").select();
      } else if (ev.altKey && /^[1-9]$/.test(ev.key) && apps[Number(ev.key) - 1]) {
        ev.preventDefault(); open(apps[Number(ev.key) - 1].id);
      } else if (ev.key === "Escape" && !$("notif-center").hidden) {
        closeCenter();
      }
    });
    document.addEventListener("click", (ev) => {
      const nc = $("notif-center");
      if (!nc.hidden && !nc.contains(ev.target) && !$("bell").contains(ev.target)) closeCenter();
    });
    mq.split.addEventListener("change", render);
    LR.adoptDemoToken("admin");
    window.addEventListener("hashchange", () => { LR.adoptDemoToken("admin"); signIn(); });
    signIn();
  }

  document.addEventListener("DOMContentLoaded", () => setTimeout(start, 0));

  return { register, open, openAbout, icon, ui, adm, store, refresh, toast: localToast, hydrateIcons,
           notifications: () => notif.items, isPhone: () => mq.phone.matches };
})();
