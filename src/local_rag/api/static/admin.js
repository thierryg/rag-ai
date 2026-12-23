/* local-rag — admin applications hosted by the shell (shell.js):
 * Dashboard, Sources, Index & jobs, Search & Chat, Models & hardware,
 * Configuration, Watcher, Security. DOM built without innerHTML (LR.el). */
"use strict";

(() => {
  const { el } = LR;
  const { ui, adm, store } = Shell;
  const $ = (id) => document.getElementById(id);

  function header(title, subtitle, ...actions) {
    return el("div", { class: "app-head" },
      el("div", {}, el("h2", { text: title }), subtitle ? el("p", { class: "muted app-sub", text: subtitle }) : null),
      actions.length ? el("div", { class: "app-actions" }, ...actions) : null);
  }

  function watchBadge(row, watch) {
    if (row.managed_by === "index") return ui.badge("off", "no definition");
    if (!row.watch) return ui.badge("off", "disabled", "Watching is disabled for this source");
    if (!watch || !watch.up) return ui.badge("err", "watcher down", watch && watch.reason ? watch.reason : "The watcher is not running");
    const w = row.watcher;
    if (!w || !w.mode) return ui.badge("off", "starting", "The watcher has not reported this source yet");
    const kind = { inotify: "ok", poll: "warn", disabled: "off", error: "err" }[w.mode] || "off";
    return ui.badge(kind, w.mode, w.last_error || w.reason || "");
  }

  function jobBadge(job) {
    if (!job) return null;
    const kind = { queued: "off", running: "busy", done: "ok", error: "err" }[job.state] || "off";
    return ui.badge(kind, job.state === "running" ? "indexing…" : job.state);
  }

  function totals(rows) {
    const idx = rows.filter((r) => r.index && r.index.indexed);
    return { collections: idx.length, files: idx.reduce((a, r) => a + r.index.files, 0),
             chunks: idx.reduce((a, r) => a + r.index.chunks, 0),
             last: Math.max(0, ...rows.map((r) => (r.index && r.index.last_indexed_at) || 0)) };
  }

  // ======================================================================== Dashboard
  const samples = [];
  function sample() {
    const m = store.get("metrics"), s = store.get("sources");
    if (!m || !s) return;
    const t = s ? totals(s.sources || []) : null;
    samples.push({ t: m.ts, questions: m.questions, llm: m.llm_requests, errors: m.llm_errors,
                   files: t ? t.files : null, chunks: t ? t.chunks : null });
    if (samples.length > 720) samples.shift();
    store.set("samples", samples);
  }
  store.on("metrics", sample);

  function deltas(key) {
    const out = [];
    for (let i = 1; i < samples.length; i++) out.push(Math.max(0, (samples[i][key] || 0) - (samples[i - 1][key] || 0)));
    return out;
  }

  Shell.register({
    id: "dashboard", title: "Dashboard", short: "Home", icon: "dashboard",
    mount(root) {
      const tiles = el("div", { class: "kpis" });
      const services = el("div"), notifs = el("div"), jobs = el("div");
      root.append(header("Dashboard", "Index, retrieval and service health at a glance."),
        tiles,
        el("p", { class: "hint trend-note", text: "Trends: one sample every 5 s since this page was loaded. Counters are cumulative since the server started." }),
        el("div", { class: "grid-3" }, ui.section("Services", services), ui.section("Recent notifications", notifs),
           ui.section("Recent jobs", jobs)));

      function tile(label, value, sub, spark, kind, app) {
        return el("button", { type: "button", class: "kpi " + (kind || ""), onclick: () => Shell.open(app) },
          el("span", { class: "kpi-label", text: label }), el("span", { class: "kpi-value", text: value }),
          el("span", { class: "kpi-sub", text: sub || "\u00a0" }), spark || el("span", { class: "spark-slot" }));
      }

      function paintTiles() {
        const s = store.get("sources"), m = store.get("metrics");
        if (!s || !m) {
          tiles.replaceChildren(...Array.from({ length: 6 }, () => el("div", { class: "kpi" }, ui.skeleton(3))));
          return;
        }
        const t = totals(s.sources || []);
        const first = samples[0], last = samples[samples.length - 1];
        const span = first && last ? last.t - first.t : 0;
        const qph = span >= 60 ? ((last.questions - first.questions) / span) * 3600 : null;
        const calls = m.llm_requests + m.llm_errors;
        const rate = calls ? (m.llm_errors / calls) * 100 : 0;
        const w = s.watch || {};
        const pending = (s.sources || []).reduce((a, r) => a + ((r.watcher && r.watcher.pending) || 0), 0);
        tiles.replaceChildren(
          tile("Documents", LR.formatNumber(t.files), "indexed files", ui.sparkline(samples.map((x) => x.files || 0), "Indexed files since page load"), "", "index"),
          tile("Chunks", LR.formatNumber(t.chunks), t.last ? "last indexed " + LR.relTime(t.last) : "never indexed",
               ui.sparkline(samples.map((x) => x.chunks || 0), "Chunks since page load"), "", "index"),
          tile("Collections", String(t.collections), (s.sources || []).length + " defined", null, "", "sources"),
          tile("Questions / hour", qph === null ? "—" : qph.toFixed(qph < 10 ? 1 : 0),
               qph === null ? "measuring…" : LR.formatNumber(m.questions) + " since server start", ui.sparkline(deltas("questions"), "Questions per 5 s since page load"), "", "search"),
          tile("LLM error rate", rate.toFixed(rate && rate < 10 ? 1 : 0) + " %", m.llm_errors + " of " + calls + " calls",
               ui.sparkline(deltas("errors"), "LLM errors per 5 s since page load"), rate > 5 ? "bad" : "", "models"),
          tile("Watcher", w.up ? "up" : "down", w.up ? (pending ? pending + " pending" : "heartbeat " + w.age_s + " s ago") : (w.reason || ""),
               null, w.up ? "good" : "bad", "watcher"));
      }

      function paintServices() {
        const st = store.get("status"), err = store.get("status:error");
        if (!st) { services.replaceChildren(err ? ui.error(err, () => Shell.refresh("status")) : ui.skeleton(4)); return; }
        const row = (name, c) => {
          const kind = !c.enabled ? "off" : c.reachable ? "ok" : "err";
          return el("li", { class: "svc" }, ui.dot(kind), el("span", { class: "svc-name", text: name }),
            el("span", { class: "mono muted svc-model", text: c.model || "" }),
            el("span", { class: "svc-state", text: !c.enabled ? "disabled" : c.reachable ? (c.latency_s !== undefined ? Math.round(c.latency_s * 1000) + " ms" : "ok") : "unreachable" }));
        };
        services.replaceChildren(el("ul", { class: "svc-list" },
          row("LLM", Object.assign({ enabled: true }, st.llm)), row("Embeddings", st.embeddings), row("Reranker", st.rerank),
          el("li", { class: "svc" }, ui.dot("ok"), el("span", { class: "svc-name", text: "Index" }),
             el("span", { class: "mono muted svc-model", text: (st.retrieval && st.retrieval.mode) || "" }),
             el("span", { class: "svc-state", text: "uptime " + Math.round(st.uptime_s / 60) + " min" }))));
      }

      function paintNotifs() {
        const items = Shell.notifications().slice(0, 6);
        notifs.replaceChildren(items.length ? el("ul", { class: "mini-list" }, ...items.map((n) =>
          el("li", { class: "mini " + n.level }, ui.dot({ success: "ok", error: "err", warning: "warn", info: "info" }[n.level] || "off"),
             el("span", { class: "mini-title", text: n.title }), ui.time(n.ts))))
          : ui.empty("No notification yet", "Events stream in live from the server."));
      }

      function paintJobs() {
        const data = store.get("jobs");
        if (!data) { jobs.replaceChildren(ui.skeleton(3)); return; }
        const list = data.jobs.slice(0, 6);
        jobs.replaceChildren(list.length ? el("ul", { class: "mini-list" }, ...list.map((j) =>
          el("li", { class: "mini" }, jobBadge(j), el("span", { class: "mini-title", text: j.collection }),
             ui.time(j.finished || j.started || j.created))))
          : ui.empty("No job since startup", "Reindex a source to start one."));
      }

      paintTiles(); paintServices(); paintNotifs(); paintJobs();
      store.on("samples", paintTiles);
      store.on("sources", paintTiles);
      store.on("status", paintServices);
      store.on("status:error", paintServices);
      store.on("notifications", paintNotifs);
      store.on("jobs", paintJobs);
      setInterval(paintNotifs, 30000);
      return { refresh: () => Shell.refresh() };
    },
  });

  // ======================================================================== Directory browser
  const browser = (() => {
    let current = null, onSelect = null, request = 0;

    function row(iconName, label, path, problem) {
      return el("li", {}, el("button", { type: "button", class: "browse-item", disabled: !!problem, onclick: () => load(path) },
        Shell.icon(iconName), el("span", { class: "browse-name", text: label }),
        problem ? el("span", { class: "muted small-text", text: problem }) : null));
    }

    // Parents outside the allowed roots are shown as plain text.
    function crumbs(d) {
      if (d.path === null) return [el("span", { text: "Allowed roots" })];
      const root = d.roots.filter((r) => d.path === r || d.path.startsWith(r === "/" ? "/" : r + "/"))
        .sort((a, b) => a.length - b.length)[0] || "/";
      const steps = [[root, root]];
      let path = root === "/" ? "" : root;
      for (const part of d.path.slice(root.length).split("/").filter(Boolean)) {
        path += "/" + part;
        steps.push([part, path]);
      }
      return steps.flatMap(([label, p], i) => {
        const sep = i && steps[i - 1][0] !== "/" ? "/" : null;
        return [sep, i === steps.length - 1 ? el("span", { "aria-current": "location", text: label })
          : el("button", { type: "button", class: "crumb", onclick: () => load(p) }, label)];
      }).filter(Boolean);
    }

    function paint() {
      const d = current;
      const hidden = $("bd-hidden").checked;
      const dirs = d.directories.filter((x) => hidden || !x.hidden);
      const skipped = d.directories.length - dirs.length;
      $("bd-scope").textContent = "Directories as seen by the local-rag service"
        + (d.roots.length ? ". Allowed roots: " + d.roots.join(", ") + "." : ".");
      $("bd-crumbs").replaceChildren(...crumbs(d));
      $("bd-notice").textContent = d.notice || "";
      const items = dirs.map((x) => row("folder", x.name, x.path, x.problem));
      if (d.parent !== null) items.unshift(row("up", "Parent directory", d.parent));
      $("bd-list").replaceChildren(el("ul", {}, ...items),
        dirs.length ? "" : el("p", { class: "muted browse-empty", text: skipped ? "Only hidden directories here." : "No sub-directory here." }),
        d.truncated ? el("p", { class: "muted browse-empty", text: "List truncated: type the path in the form to go further." }) : "");
      $("bd-list").scrollTop = 0;
      $("bd-select").disabled = !d.selectable;
      $("bd-reason").textContent = d.path === null ? "Open a root to select a directory."
        : d.selectable ? "Selected: " + d.path : "Cannot be indexed: " + d.errors.join("; ");
    }

    async function load(path) {
      const id = ++request;
      $("bd-select").disabled = true;
      $("bd-list").setAttribute("aria-busy", "true");
      try {
        const d = await adm("/api/v1/admin/sources/browse", { method: "POST", body: { path } });
        if (id !== request) return;
        current = d;
        paint();
        $("bd-list").focus();
      } catch (err) {
        if (id !== request) return;
        $("bd-notice").textContent = err.message;
        $("bd-select").disabled = !(current && current.selectable);
      } finally {
        if (id === request) $("bd-list").removeAttribute("aria-busy");
      }
    }

    function open(path, done) {
      onSelect = done;
      current = null;
      for (const id of ["bd-scope", "bd-crumbs", "bd-notice", "bd-list", "bd-reason"]) $(id).replaceChildren();
      $("browse-dialog").showModal();
      load(path);
    }

    document.addEventListener("DOMContentLoaded", () => {
      $("bd-hidden").addEventListener("change", () => { if (current) paint(); });
      $("bd-select").addEventListener("click", () => {
        $("browse-dialog").close();
        onSelect(current.path);
      });
      $("browse-dialog").addEventListener("close", () => { request++; });
    });
    return { open };
  })();

  // ======================================================================== Sources
  const sourceForm = (() => {
    let editing = null, opener = null;
    const fields = ["name", "path", "groups", "include", "exclude", "watch", "schedule", "description"];
    const lines = (v) => v.split("\n").map((x) => x.trim()).filter(Boolean);

    function clearErrors() {
      $("sf-general").replaceChildren();
      for (const f of fields) {
        const e = $("sf-" + f + "-err");
        if (e) e.textContent = "";
        const input = $("sf-" + f);
        if (input) input.removeAttribute("aria-invalid");
      }
    }

    function open(row, from) {
      editing = row ? row.name : null;
      opener = from || document.activeElement;
      clearErrors();
      $("sf-check").replaceChildren();
      $("sf-title").textContent = row ? "Edit source " + row.name : "Add a source";
      $("sf-submit").textContent = row ? "Save changes" : "Add and index";
      $("sf-name").value = row ? row.name : "";
      $("sf-name").disabled = !!row;
      $("sf-path").value = row ? row.path || "" : "";
      $("sf-groups").value = row ? (row.groups || []).join(", ") : "public";
      $("sf-include").value = row ? (row.include || []).join("\n") : "";
      $("sf-exclude").value = row ? (row.exclude || []).join("\n") : "";
      $("sf-watch").checked = row ? !!row.watch : true;
      $("sf-schedule").value = row ? row.schedule || "daily" : "daily";
      $("sf-description").value = row ? row.description || "" : "";
      $("source-form-dialog").showModal();
      (row ? $("sf-path") : $("sf-name")).focus();
    }

    function body() {
      const b = {
        path: $("sf-path").value.trim(),
        groups: $("sf-groups").value.split(",").map((x) => x.trim()).filter(Boolean),
        include: lines($("sf-include").value), exclude: lines($("sf-exclude").value),
        watch: $("sf-watch").checked, schedule: $("sf-schedule").value,
        description: $("sf-description").value.trim(),
      };
      if (!editing) b.name = $("sf-name").value.trim();
      return b;
    }

    function showErrors(err) {
      const d = err.details || {};
      const map = d.fields || {};
      let first = null;
      for (const [f, msgs] of Object.entries(map)) {
        const target = $("sf-" + f + "-err");
        if (target) {
          target.textContent = msgs.join(" ");
          $("sf-" + f).setAttribute("aria-invalid", "true");
          if (!first) first = $("sf-" + f);
        }
      }
      const general = map._ || (Object.keys(map).length ? [] : [err.message]);
      $("sf-general").replaceChildren(...(general.length || !Object.keys(map).length
        ? [el("p", { text: Object.keys(map).length ? general.join(" ") : err.message })] : []));
      if (!Object.keys(map).length || map._) $("sf-general").prepend(el("strong", { text: "The source was not saved. " }));
      (first || $("sf-path")).focus();
    }

    async function submit(ev) {
      ev.preventDefault();
      clearErrors();
      const btn = $("sf-submit");
      btn.disabled = true;
      try {
        const res = editing
          ? await adm("/api/v1/admin/sources/" + encodeURIComponent(editing), { method: "PUT", body: body() })
          : await adm("/api/v1/admin/sources", { method: "POST", body: body() });
        $("source-form-dialog").close();
        Shell.toast("success", editing ? "Source saved" : "Source added",
                    (res.job_id ? "Indexing started. " : "") + (res.warnings || []).join(" "));
        Shell.refresh("sources", "jobs");
      } catch (err) {
        showErrors(err);
      } finally {
        btn.disabled = false;
      }
    }

    async function checkPath() {
      const box = $("sf-check");
      const path = $("sf-path").value.trim();
      box.replaceChildren(el("p", { class: "muted", text: "Checking " + (path || "(empty)") + "…" }));
      try {
        const r = await adm("/api/v1/admin/sources/check-path", { method: "POST", body: { path } });
        const out = [];
        if (r.ok) {
          const e = r.file_estimate || {};
          out.push(el("p", { class: "ok-text" }, el("strong", { text: "Path is usable. " }),
            "About " + (e.capped ? "more than " : "") + LR.formatNumber(e.files) + " files in " +
            LR.formatNumber(e.directories) + " directories" + (e.capped ? " (count stopped early)." : ".")));
        } else {
          out.push(el("ul", { class: "error-list" }, ...r.errors.map((x) => el("li", { text: x }))));
        }
        if (r.sandbox_hint) {
          const h = r.sandbox_hint;
          out.push(el("div", { class: "sandbox-hint" },
            el("p", { class: "hint-title", text: "Hidden by the systemd sandbox?" }),
            el("p", { text: h.reason }),
            el("p", { class: "muted" }, "Drop-in (template ", el("code", { text: h.dropin_template }), "), for each unit:"),
            el("pre", { class: "code" }, h.dropin_paths.join("\n")),
            el("pre", { class: "code" }, h.dropin),
            el("p", { class: "muted", text: "Grant read access to the local-rag group, then reload:" }),
            el("pre", { class: "code" }, [...h.acl, ...h.commands].join("\n"))));
        }
        box.replaceChildren(...out);
      } catch (err) {
        box.replaceChildren(el("p", { class: "error-text", text: err.message }));
      }
    }

    document.addEventListener("DOMContentLoaded", () => {
      $("source-form").addEventListener("submit", submit);
      $("sf-check-btn").addEventListener("click", checkPath);
      $("sf-browse-btn").addEventListener("click", () => browser.open($("sf-path").value.trim(), (path) => {
        $("sf-path").value = path;
        $("sf-path-err").textContent = "";
        $("sf-path").removeAttribute("aria-invalid");
        checkPath();
      }));
      $("source-form-dialog").addEventListener("close", () => { if (opener && document.contains(opener)) opener.focus(); });
    });
    return { open };
  })();

  const removeDialog = (() => {
    let target = null, opener = null;
    function sync() {
      const purge = $("rm-purge").checked;
      $("rm-confirm-box").hidden = !purge;
      $("rm-submit").disabled = purge && $("rm-confirm").value !== target.name;
      $("rm-submit").textContent = purge ? "Remove and delete content" : "Remove";
    }
    function open(row, opts = {}) {
      target = row;
      opener = document.activeElement;
      const definition = row.managed_by === "admin";
      $("rm-title").textContent = definition ? "Remove source " + row.name : "Delete indexed content of " + row.name;
      $("rm-text").textContent = definition
        ? "The source definition is removed and the watcher stops following " + (row.path || "it") +
          ". Files on disk are never touched. Without the option below, the indexed content stays searchable."
        : "This collection has no editable definition. Deleting its indexed content removes it from search results.";
      $("rm-purge").checked = !!opts.purge || !definition;
      $("rm-purge").disabled = !definition;
      $("rm-confirm").value = "";
      $("rm-name").textContent = row.name;
      $("rm-error").replaceChildren();
      sync();
      $("remove-dialog").showModal();
      ($("rm-purge").checked ? $("rm-confirm") : $("rm-purge")).focus();
    }
    async function submit(ev) {
      ev.preventDefault();
      const purge = $("rm-purge").checked;
      try {
        const res = await adm("/api/v1/admin/sources/" + encodeURIComponent(target.name) + (purge ? "?purge_index=1" : ""),
                              { method: "DELETE", body: purge ? { confirm: $("rm-confirm").value } : undefined });
        $("remove-dialog").close();
        Shell.toast("warning", "Removed " + target.name, res.purged ? "Indexed content deleted." : (res.warnings || []).join(" "));
        Shell.refresh("sources", "jobs");
      } catch (err) {
        $("rm-error").replaceChildren(el("p", { text: err.message }));
      }
    }
    document.addEventListener("DOMContentLoaded", () => {
      $("rm-purge").addEventListener("change", () => { sync(); if ($("rm-purge").checked) $("rm-confirm").focus(); });
      $("rm-confirm").addEventListener("input", sync);
      $("remove-form").addEventListener("submit", submit);
      $("remove-dialog").addEventListener("close", () => { if (opener && document.contains(opener)) opener.focus(); });
    });
    return { open };
  })();

  async function reindex(name) {
    try {
      await adm("/api/v1/admin/sources/" + encodeURIComponent(name) + "/reindex", { method: "POST" });
      Shell.refresh("sources", "jobs");
    } catch (err) {
      Shell.toast("error", "Reindex of " + name + " refused", err.message);
    }
  }

  Shell.register({
    id: "sources", title: "Sources", icon: "sources",
    mount(root) {
      const add = el("button", { type: "button", class: "primary", onclick: (ev) => sourceForm.open(null, ev.currentTarget) },
                     Shell.icon("plus"), " Add source");
      const policy = el("p", { class: "hint" });
      const warnings = el("div", { class: "warnings", role: "status" });
      const body = el("div", {}, ui.skeleton(5));
      const live = el("p", { class: "sr-only", "aria-live": "polite" });
      root.append(header("Sources", "Directories indexed by local-rag. Changes apply without restarting the services.", add),
                  policy, warnings, body, live,
                  el("p", { class: "hint readonly-note" }, Shell.icon("lock", "inline"),
                     " Rows marked ", el("strong", { text: "config file" }),
                     " are defined in config.toml: edit the file or the Ansible variables, then reload the services."));
      let lastNames = "";

      function paint() {
        const data = store.get("sources"), err = store.get("sources:error");
        if (!data) { body.replaceChildren(err ? ui.error(err, () => Shell.refresh("sources")) : ui.skeleton(5)); return; }
        const p = data.policy || {};
        policy.replaceChildren("Managed sources file: ", el("code", { text: data.sources_file }),
          p.source_roots && p.source_roots.length ? ". Allowed roots: " + p.source_roots.join(", ") : ". Any readable directory except denied paths.");
        warnings.replaceChildren(...(data.warnings || []).map((w) => el("p", { class: "warn-box", text: w })));
        const rows = data.sources || [];
        if (!rows.length) {
          body.replaceChildren(ui.empty("No source yet", "Add a directory to index it and keep it up to date.",
            el("button", { type: "button", class: "primary", onclick: (ev) => sourceForm.open(null, ev.currentTarget) }, "Add source")));
          return;
        }
        const trs = rows.map((r) => {
          const readOnly = r.managed_by === "config";
          const w = r.watcher || {};
          return el("tr", { class: readOnly ? "readonly" : "" },
            el("th", { scope: "row" },
              el("div", { class: "cell-name" }, el("span", { text: r.name }),
                 readOnly ? ui.badge("lock", "config file", "Defined in config.toml (read-only here)") : null,
                 r.managed_by === "index" ? ui.badge("warn", "index only", "Indexed content without a definition") : null,
                 jobBadge(r.job && (r.job.state === "running" || r.job.state === "queued") ? r.job : null)),
              r.description ? el("div", { class: "cell-desc muted", text: r.description }) : null),
            el("td", { class: "mono path-cell", title: r.path || "" }, r.path || "—",
               r.path_visible === false ? el("div", { class: "cell-warn", text: (r.path_errors || [])[0] || "not visible" }) : null),
            el("td", { text: (r.groups || []).join(", ") || "—" }),
            el("td", {}, watchBadge(r, data.watch)),
            el("td", { class: "num" }, LR.formatNumber(r.index.files), el("span", { class: "muted", text: " / " + LR.formatNumber(r.index.chunks) })),
            el("td", {}, ui.time(r.index.last_indexed_at)),
            el("td", { class: "num" }, w.pending ? ui.badge("warn", String(w.pending)) : el("span", { class: "muted", text: "0" })),
            el("td", {}, ui.time(w.last_event_at)),
            el("td", { class: "actions" },
              r.editable ? el("button", { type: "button", class: "small ghost", "aria-label": "Edit " + r.name,
                                          onclick: (ev) => sourceForm.open(r, ev.currentTarget) }, "Edit") : null,
              r.managed_by !== "index" ? el("button", { type: "button", class: "small ghost", "aria-label": "Reindex " + r.name,
                disabled: !!(r.job && (r.job.state === "running" || r.job.state === "queued")), onclick: () => reindex(r.name) }, "Reindex") : null,
              r.editable || r.managed_by === "index" ? el("button", { type: "button", class: "small ghost danger-text",
                "aria-label": "Remove " + r.name, onclick: () => removeDialog.open(r) }, "Remove") : null,
              readOnly ? el("span", { class: "lock-hint", title: "Defined in config.toml: edit the file or the Ansible variables",
                                      "aria-label": "Read-only: defined in config.toml" }, Shell.icon("lock", "inline")) : null));
        });
        body.replaceChildren(ui.table([
          { label: "Name" }, { label: "Path" }, { label: "Groups" }, { label: "Watch" }, { label: "Files / chunks", num: true },
          { label: "Last indexed" }, { label: "Pending", num: true }, { label: "Last event" }, { label: "Actions", sr: true }],
          trs, { caption: "Indexed sources", cls: "sources-table" }));
        const names = rows.map((r) => r.name).join(",");
        if (lastNames && names !== lastNames) live.textContent = "Sources list updated: " + rows.length + " sources.";
        lastNames = names;
      }
      store.on("sources", paint);
      store.on("sources:error", paint);
      return { refresh: () => Shell.refresh("sources") };
    },
  });

  // ======================================================================== Index & jobs
  Shell.register({
    id: "index", title: "Index & jobs", short: "Index", icon: "index",
    mount(root) {
      const colls = el("div", {}, ui.skeleton(4));
      const jobs = el("div", {}, ui.skeleton(4));
      root.append(header("Index & jobs", "Indexed collections and background indexing runs."),
        ui.section("Collections", colls), ui.section("Job history", jobs));

      function paintCollections() {
        const data = store.get("sources"), err = store.get("sources:error");
        if (!data) { colls.replaceChildren(err ? ui.error(err, () => Shell.refresh("sources")) : ui.skeleton(4)); return; }
        const rows = (data.sources || []);
        if (!rows.length) { colls.replaceChildren(ui.empty("Nothing indexed", "Add a source to build the index.")); return; }
        colls.replaceChildren(ui.table([{ label: "Collection" }, { label: "Root" }, { label: "Files", num: true },
          { label: "Chunks", num: true }, { label: "Last indexed" }, { label: "State" }, { label: "Actions", sr: true }],
          rows.map((r) => el("tr", {},
            el("th", { scope: "row", text: r.name }),
            el("td", { class: "mono path-cell", title: r.index.root || r.path || "", text: r.index.root || r.path || "—" }),
            el("td", { class: "num", text: LR.formatNumber(r.index.files) }),
            el("td", { class: "num", text: LR.formatNumber(r.index.chunks) }),
            el("td", {}, ui.time(r.index.last_indexed_at)),
            el("td", {}, r.job ? jobBadge(r.job) : r.index.indexed ? ui.badge("ok", "indexed") : ui.badge("off", "not indexed")),
            el("td", { class: "actions" },
              r.managed_by !== "index" ? el("button", { type: "button", class: "small ghost", "aria-label": "Reindex " + r.name,
                disabled: !!(r.job && (r.job.state === "running" || r.job.state === "queued")), onclick: () => reindex(r.name) }, "Reindex") : null,
              (r.editable || r.managed_by === "index") && r.index.indexed ? el("button", { type: "button", class: "small ghost danger-text",
                "aria-label": "Purge " + r.name, onclick: () => removeDialog.open(r, { purge: true }) }, "Purge") : null))),
          { caption: "Indexed collections" }));
      }

      function paintJobs() {
        const data = store.get("jobs"), err = store.get("jobs:error");
        if (!data) { jobs.replaceChildren(err ? ui.error(err, () => Shell.refresh("jobs")) : ui.skeleton(4)); return; }
        if (!data.jobs.length) { jobs.replaceChildren(ui.empty("No job since startup", "Jobs started from the UI, the API or a source change appear here.")); return; }
        jobs.replaceChildren(el("ol", { class: "job-list" }, ...data.jobs.map((j) => {
          const dur = j.finished && j.started ? (j.finished - j.started).toFixed(1) + " s"
                    : j.started ? "running for " + Math.round(Date.now() / 1000 - j.started) + " s" : "queued";
          const r = j.report;
          return el("li", { class: "job " + j.state },
            el("div", { class: "job-head" }, jobBadge(j), el("strong", { text: j.collection }),
               el("span", { class: "muted", text: dur }), ui.time(j.finished || j.started || j.created)),
            j.state === "running" ? el("span", { class: "progress wide", role: "progressbar", "aria-label": "Indexing " + j.collection },
                                       el("span", { class: "progress-bar" })) : null,
            r ? el("p", { class: "job-summary", text: [r.indexed + " indexed", r.unchanged + " unchanged", (r.deleted || 0) + " deleted",
                                                       r.chunks + " chunks", r.embedded ? r.embedded + " embedded" : null].filter(Boolean).join(" · ") }) : null,
            j.error ? el("p", { class: "error-text mono", text: j.error }) : null,
            el("details", {}, el("summary", { text: "Details" }),
               el("pre", { class: "code", text: JSON.stringify(j, null, 2) })));
        })));
      }
      store.on("sources", paintCollections);
      store.on("sources:error", paintCollections);
      store.on("jobs", paintJobs);
      store.on("jobs:error", paintJobs);
      return { refresh: () => Shell.refresh("sources", "jobs") };
    },
  });

  /* FTS5 snippets mark matches with »...«: render them as <mark>, as text nodes only. */
  function highlight(text) {
    const out = [];
    const re = /\u00bb([^\u00ab]*)\u00ab/g;
    let last = 0, m;
    while ((m = re.exec(text || "")) !== null) {
      if (m.index > last) out.push(text.slice(last, m.index));
      out.push(el("mark", { text: m[1] }));
      last = re.lastIndex;
    }
    out.push((text || "").slice(last));
    return out;
  }

  // ======================================================================== Search & Chat
  Shell.register({
    id: "search", title: "Search & Chat", short: "Search", icon: "search",
    mount(root) {
      const viewer = LR.createSourceViewer({ dialog: $("source-dialog"), title: $("source-title"),
                                             body: $("source-body"), kind: "admin" });
      const modeAsk = el("input", { type: "radio", name: "sc-mode", id: "sc-mode-ask", value: "ask", checked: true });
      const modeSearch = el("input", { type: "radio", name: "sc-mode", id: "sc-mode-search", value: "search" });
      const collBox = el("div", { class: "chips", role: "group", "aria-label": "Collections" });
      const retrieval = el("select", { id: "sc-retrieval", "aria-label": "Search mode" },
        ...["hybrid", "bm25", "vector", "exact"].map((m) => el("option", { value: m, text: m })));
      const log = el("div", { class: "log chat-log", role: "log", "aria-label": "Conversation" });
      const empty = el("div", { class: "empty" }, el("p", { class: "state-title", text: "Ask your document base" }),
        el("p", { class: "muted", text: "Answers rely only on retrieved passages; each citation opens the exact source lines." }));
      log.append(empty);
      const results = el("div", { class: "search-results", hidden: true, "aria-live": "polite" });
      const status = el("p", { class: "sr-only", "aria-live": "polite" });
      const input = el("textarea", { id: "sc-input", rows: "2", maxlength: "8000", "data-autofocus": "",
                                     placeholder: "Ask a question (Enter to send, Shift+Enter for a new line)" });
      const send = el("button", { type: "submit", class: "primary", text: "Send" });
      const stop = el("button", { type: "button", class: "danger", text: "Stop", hidden: true });
      const form = el("form", { class: "composer" }, el("label", { for: "sc-input", class: "sr-only", text: "Question or search query" }),
                      input, el("div", { class: "composer-actions" }, send, stop));
      root.append(header("Search & Chat", "Grounded answers with citations, or raw retrieval results."),
        el("div", { class: "sc-toolbar" },
          el("div", { class: "segmented", role: "radiogroup", "aria-label": "Mode" },
            modeAsk, el("label", { for: "sc-mode-ask", text: "Ask" }), modeSearch, el("label", { for: "sc-mode-search", text: "Search" })),
          retrieval, collBox),
        el("div", { class: "sc-main" }, log, results), status, form);

      const chat = LR.createChat({ kind: "admin", log, empty, viewer, announce: (t) => { status.textContent = t; },
        onBusy: (on) => { send.disabled = on; stop.hidden = !on; if (!on) input.focus(); } });
      const mode = () => (modeSearch.checked ? "search" : "ask");
      const selected = () => [...collBox.querySelectorAll("input:checked")].map((i) => i.value);
      function syncMode() {
        const s = mode() === "search";
        results.hidden = !s; log.hidden = s; retrieval.disabled = !s;
        input.placeholder = s ? "Search the index (Enter)" : "Ask a question (Enter to send, Shift+Enter for a new line)";
        send.textContent = s ? "Search" : "Send";
      }
      modeAsk.addEventListener("change", syncMode);
      modeSearch.addEventListener("change", syncMode);
      syncMode();

      async function search(q) {
        results.replaceChildren(ui.skeleton(4));
        try {
          const cols = selected();
          const data = await adm("/api/v1/search", { method: "POST",
            body: { query: q, k: 20, mode: retrieval.value, collections: cols.length ? cols : undefined } });
          if (!data.hits.length) { results.replaceChildren(ui.empty("No result", "No passage matches \u201c" + q + "\u201d.")); return; }
          results.replaceChildren(el("p", { class: "muted", text: data.hits.length + " passages for \u201c" + q + "\u201d" }),
            el("ol", { class: "hits" }, ...data.hits.map((h, i) => el("li", { class: "hit" },
              el("button", { type: "button", class: "source-link", onclick: () => viewer.open(h, i + 1) },
                 el("span", { class: "path", text: h.citation })),
              h.heading ? el("span", { class: "muted heading", text: h.heading }) : null,
              el("p", { class: "snippet" }, ...highlight(h.snippet)),
              el("span", { class: "muted small-text", text: "score " + h.score + " · " + (h.language || "") })))));
          status.textContent = data.hits.length + " results";
        } catch (err) {
          results.replaceChildren(ui.error(err));
        }
      }

      form.addEventListener("submit", (ev) => {
        ev.preventDefault();
        const q = input.value.trim();
        if (!q) return;
        if (mode() === "search") { search(q); return; }
        if (chat.busy()) return;
        input.value = "";
        chat.ask(q, selected());
      });
      input.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); form.requestSubmit(); }
      });
      stop.addEventListener("click", () => chat.stop());
      store.on("sources", (data) => {
        const have = selected();
        const names = (data.sources || []).filter((r) => r.index && r.index.indexed).map((r) => r.name);
        if (names.join(",") === collBox.getAttribute("data-names")) return;
        collBox.setAttribute("data-names", names.join(","));
        collBox.replaceChildren(...names.map((n) => el("label", { class: "chip" },
          el("input", { type: "checkbox", value: n, checked: have.includes(n) }), el("span", { text: n }))));
      });
      return {
        search(q) { modeSearch.checked = true; syncMode(); input.value = q; search(q); },
      };
    },
  });

  // ======================================================================== Models & hardware
  Shell.register({
    id: "models", title: "Models & hardware", short: "Models", icon: "models",
    mount(root) {
      const hw = el("div", {}, ui.skeleton(4)), servers = el("div", {}, ui.skeleton(3)),
            fit = el("div", {}, ui.skeleton(3)), recs = el("div", {}, ui.skeleton(5));
      const refreshBtn = el("button", { type: "button", class: "ghost", onclick: () => load(true) }, Shell.icon("refresh"), " Probe again");
      root.append(header("Models & hardware", "Read-only. Detection is cached for 60 s; sizes are estimates.", refreshBtn),
        el("div", { class: "grid-2" }, ui.section("Hardware", hw), ui.section("Configured models", fit)),
        ui.section("LLM servers and clients", servers), ui.section("Recommendations", recs));
      let loaded = false;

      function paintHardware(d) {
        const h = d.hardware, mem = h.memory || {}, cpu = h.cpu || {};
        hw.replaceChildren(ui.kv([
          ["CPU", (cpu.model || "?") + " · " + (cpu.physical_cores || "?") + " cores / " + (cpu.logical_cpus || "?") + " threads"],
          ["Features", ["AVX2", cpu.avx2, "AVX-512", cpu.avx512, "AMX", cpu.amx].reduce((a, v, i, arr) => (i % 2 === 0 && arr[i + 1] ? a.concat(v) : a), []).join(", ") || "none detected"],
          ["Memory", LR.formatBytes(mem.total_bytes) + " total · " + LR.formatBytes(mem.available_bytes) + " available"],
          ["GPU", (h.gpus || []).length ? (h.gpus || []).map((g) => g.name + (g.vram_total_bytes ? " (" + LR.formatBytes(g.vram_total_bytes) + ")" : "")).join("; ") : "none detected"],
          ["Disk", h.disk ? LR.formatBytes(h.disk.free_bytes) + " free of " + LR.formatBytes(h.disk.total_bytes) + " (" + h.disk.path + ")" : null],
          ["Probed", LR.relTime(d.generated_at) + (d.cached ? " (cached)" : "")]]),
          ...(h.warnings || []).map((w) => el("p", { class: "warn-box", text: w })));
        const configured = d.configured || [];
        const usable = (ep) => (d.servers || []).some((s) => s.endpoints && s.endpoints[ep] && s.endpoints[ep].present);
        servers.replaceChildren(
          (d.servers || []).length ? ui.table([{ label: "Server" }, { label: "URL" }, { label: "Version" }, { label: "Models" }, { label: "Protocols" }],
            d.servers.map((s) => el("tr", {}, el("th", { scope: "row", text: s.label }), el("td", { class: "mono", text: s.url }),
              el("td", { text: s.version || "—" }), el("td", { class: "mono small-text", text: (s.models || []).slice(0, 6).join(", ") + ((s.models || []).length > 6 ? " …" : "") }),
              el("td", {}, ...Object.entries(s.endpoints || {}).map(([ep, v]) => ui.badge(v.present ? "ok" : v.present === false ? "off" : "warn", ep.replace("/v1/", ""), ep + ": HTTP " + v.status))))),
            { caption: "Detected LLM servers" })
            : ui.empty("No local LLM server detected", "Probed the usual ports of Ollama, llama-server, vLLM and LM Studio on 127.0.0.1."),
          el("h4", { class: "sub-title", text: "Configured endpoints" }),
          el("ul", { class: "svc-list" }, ...configured.map((c) => el("li", { class: "svc" },
            ui.dot(!c.enabled ? "off" : c.reachable ? "ok" : "err"), el("span", { class: "svc-name", text: c.role }),
            el("span", { class: "mono muted svc-model", text: (c.model || "") + " @ " + c.base_url }),
            el("span", { class: "svc-state", text: !c.enabled ? "disabled" : c.reachable ? (c.latency_s !== undefined ? Math.round(c.latency_s * 1000) + " ms" : "ok") : (c.error || "unreachable") })))),
          el("h4", { class: "sub-title", text: "Client compatibility (any detected server)" }),
          el("div", { class: "chips" }, ...(d.clients || []).map((c) => ui.badge(usable(c.requires) ? "ok" : "off",
            c.client, c.client + " needs " + c.requires + (usable(c.requires) ? " (available)" : " (not detected)")))));
      }

      function paintRecs(r) {
        fit.replaceChildren(el("ul", { class: "fit-list" }, ...r.configured.map((c) => el("li", { class: "fit" },
          el("div", {}, el("strong", { text: c.role }), " ", el("span", { class: "mono", text: c.model || "—" })),
          c.in_catalog ? el("div", {}, ui.badge(c.placement ? (c.placement === "gpu" ? "ok" : c.placement === "cpu" ? "warn" : "warn") : "err",
                                                c.placement ? "fits: " + c.placement : "does not fit"),
                            el("span", { class: "muted", text: " " + LR.formatBytes(c.estimate.total_bytes) + " estimated (" + c.estimate.quant + ", " + c.estimate.context + " tokens)" }))
                       : el("div", { class: "muted", text: "Not in the catalog: no fit estimate." })))),
          el("p", { class: "hint", text: "Budgets: VRAM " + LR.formatBytes(r.budgets.vram) + ", RAM " + LR.formatBytes(r.budgets.ram) + ". " + r.label + "." }));
        recs.replaceChildren(el("div", { class: "rec-grid" }, ...r.results.map((res) => el("article", { class: "rec" },
          el("h4", {}, res.use, " ", el("span", { class: "muted small-text", text: "engine " + res.engine })),
          res.recommendations.length ? el("ol", { class: "rec-list" }, ...res.recommendations.map((x) => el("li", {},
            el("div", {}, el("strong", { class: "mono", text: x.id }), " ", ui.badge(x.placement === "gpu" ? "ok" : "warn", x.placement), " ",
               el("span", { class: "muted small-text", text: x.quant + " · " + LR.formatBytes(x.estimate.total_bytes) })),
            el("p", { class: "small-text muted", text: x.why.slice(0, 2).join("; ") }),
            el("code", { class: "cmd", text: x.command }))))
            : ui.empty("No model fits", "The catalog has no model for this budget.")))));
      }

      async function load(refresh) {
        try {
          const d = await adm("/api/v1/admin/hardware" + (refresh ? "?refresh=1" : ""));
          paintHardware(d);
        } catch (err) { hw.replaceChildren(ui.error(err, () => load(true))); servers.replaceChildren(); }
        try {
          paintRecs(await adm("/api/v1/admin/models/recommend"));
        } catch (err) { recs.replaceChildren(ui.error(err, () => load(false))); fit.replaceChildren(); }
      }
      return { show() { if (!loaded) { loaded = true; load(false); } }, refresh: () => load(true) };
    },
  });

  // ======================================================================== Configuration
  Shell.register({
    id: "config", title: "Configuration", short: "Config", icon: "config",
    mount(root) {
      const path = el("span", { class: "muted mono" });
      const editor = el("textarea", { id: "cfg-editor", class: "editor", spellcheck: "false", rows: "22", "aria-describedby": "cfg-result" });
      const result = el("div", { id: "cfg-result", class: "result", role: "status", "aria-live": "polite" });
      const validate = el("button", { type: "button", class: "ghost", text: "Validate" });
      const save = el("button", { type: "button", class: "primary", text: "Save" });
      root.append(header("Configuration", "TOML file of the services. No secret here: *_env keys name environment variables."),
        el("div", { class: "notice" }, el("strong", { text: "Restart required. " }),
           "Saved changes are reloaded live when the service watches this file; listener settings (api.*) and paths.db need a restart. Sources are managed in the Sources app."),
        el("p", {}, "File: ", path),
        el("label", { for: "cfg-editor", class: "sr-only", text: "TOML content of the configuration" }), editor,
        el("div", { class: "row end" }, validate, save), result);
      let loaded = false;

      function show(items) {
        result.replaceChildren(...items.map((i) => el("p", { class: i.level === "err" ? "error-text" : i.level === "warn" ? "warn-text" : "ok-text", text: i.text })));
      }
      async function load() {
        editor.disabled = true;
        try {
          const cfg = await adm("/api/v1/admin/config");
          editor.value = cfg.toml;
          path.textContent = cfg.path ? cfg.path + (cfg.writable ? "" : " (read-only)") : (cfg.source ? cfg.source + " (read-only)" : "no file");
          save.disabled = !cfg.writable;
          if (!cfg.writable && cfg.reason) show([{ level: "warn", text: cfg.reason }]);
        } catch (err) {
          show([{ level: "err", text: err.message }]);
        }
        editor.disabled = false;
      }
      async function submit(dry) {
        try {
          const res = await adm("/api/v1/admin/config" + (dry ? "?dry_run=1" : ""), { method: "PUT", text: editor.value });
          const items = [{ level: "ok", text: dry ? "Configuration is valid." : "Saved to " + res.path +
            (res.backup ? " (backup: " + res.backup + ")" : "") +
            (res.restart_required ? ". Restart the services to apply it." : ". Applied without a restart.") }];
          for (const w of res.warnings || []) items.push({ level: "warn", text: "Warning: " + w });
          show(items);
        } catch (err) {
          const items = [{ level: "err", text: err.message }];
          const d = err.details || {};
          for (const e of d.errors || []) items.push({ level: "err", text: "• " + e });
          for (const w of d.warnings || []) items.push({ level: "warn", text: "Warning: " + w });
          show(items);
        }
      }
      validate.addEventListener("click", () => submit(true));
      save.addEventListener("click", () => submit(false));
      return { show() { if (!loaded) { loaded = true; load(); } }, refresh: load };
    },
  });

  // ======================================================================== Watcher
  Shell.register({
    id: "watcher", title: "Watcher", icon: "watcher",
    mount(root) {
      const summary = el("div", {}, ui.skeleton(3)), guide = el("div"), table = el("div", {}, ui.skeleton(4));
      root.append(header("Watcher", "inotify watcher state, read from its status file (refreshed every 5 s)."),
        el("div", { class: "grid-2" }, ui.section("Service", summary), guide), ui.section("Collections", table));

      function paint() {
        const data = store.get("sources"), err = store.get("sources:error");
        if (!data) { summary.replaceChildren(err ? ui.error(err) : ui.skeleton(3)); return; }
        const w = data.watch || {};
        const ino = w.inotify || {};
        const used = ino.watches_used || 0, max = ino.max_user_watches || 0;
        const pct = max ? Math.min(100, (used / max) * 100) : 0;
        const meter = el("span", { class: "meter" + (pct > 80 ? " high" : "") }, el("span", { class: "meter-bar" }));
        meter.querySelector(".meter-bar").style.setProperty("--pct", pct + "%");
        summary.replaceChildren(ui.kv([
          ["State", el("span", {}, ui.badge(w.up ? "ok" : "err", w.up ? "up" : "down"), w.up ? "" : " " + (w.reason || ""))],
          ["Heartbeat", w.age_s !== null && w.age_s !== undefined ? w.age_s + " s ago (every " + w.heartbeat_s + " s)" : "—"],
          ["Process", w.pid ? "pid " + w.pid : null],
          ["Started", typeof w.started_at === "number" ? ui.time(w.started_at) : (w.started_at || null)],
          ["inotify watches", max ? el("span", { class: "meter-wrap" }, meter, el("span", { text: " " + LR.formatNumber(used) + " / " + LR.formatNumber(max) })) : null],
          ["Status file", el("code", { text: w.status_file || "—" })]]),
          ...((w.errors || []).map((e) => el("p", { class: "error-text", text: typeof e === "string" ? e : JSON.stringify(e) }))));
        const rows = (data.sources || []).filter((r) => r.managed_by !== "index");
        const modes = rows.map((r) => r.watcher && r.watcher.mode);
        const tips = [];
        if (!w.up) tips.push(["The watcher is not running", "Check the service with systemctl status local-rag-watch and its log with journalctl -u local-rag-watch. For a per-user install, run local-rag watch. Until it runs, new files are indexed only by the scheduled or manual reindex."]);
        if (modes.includes("poll")) tips.push(["Polling mode", "inotify is unavailable for these directories (network or FUSE filesystem) or the watch limit is exhausted. Changes are detected by a periodic rescan (watch.poll_fallback_s). Raise the limit with sysctl fs.inotify.max_user_watches=524288 in /etc/sysctl.d/ if it is the cause."]);
        if (modes.includes("error")) tips.push(["Watch error", "The directory could not be watched (removed, unreadable, or hidden by the systemd sandbox). The last error is shown in the table; check the path with Sources > Edit > Check path."]);
        guide.replaceChildren(tips.length ? ui.section("Guidance", ...tips.map(([t, d]) => el("div", { class: "tip" }, el("strong", { text: t }), el("p", { text: d }))))
                                          : ui.section("Guidance", ui.empty("All sources are watched", "New and modified files are reindexed after watch.debounce_s seconds.")));
        if (!rows.length) { table.replaceChildren(ui.empty("No source", "Add a source to watch it.")); return; }
        const anyError = rows.some((r) => r.watcher && r.watcher.last_error);
        const cols = [{ label: "Collection" }, { label: "Mode" }, { label: "Watched dirs", num: true }, { label: "Pending", num: true },
          { label: "Last event" }, { label: "Last index" }, { label: "Indexed / deleted", num: true }];
        if (anyError) cols.push({ label: "Last error" });
        table.replaceChildren(ui.table(cols,
          rows.map((r) => {
            const x = r.watcher || {};
            return el("tr", {}, el("th", { scope: "row", text: r.name }),
              el("td", {}, watchBadge(r, w), x.reason ? el("div", { class: "muted small-text", text: x.reason }) : null),
              el("td", { class: "num", text: x.watched_dirs !== undefined && x.watched_dirs !== null ? LR.formatNumber(x.watched_dirs) : "—" }),
              el("td", { class: "num", text: String(x.pending || 0) }), el("td", {}, ui.time(x.last_event_at)),
              el("td", {}, ui.time(x.last_index_at), x.last_index_ok === false ? ui.badge("err", "failed") : null),
              el("td", { class: "num", text: (x.files_indexed || 0) + " / " + (x.files_deleted || 0) }),
              anyError ? el("td", { class: "error-text small-text", text: x.last_error || "" }) : null);
          }), { caption: "Watcher state per collection" }));
      }
      store.on("sources", paint);
      store.on("sources:error", paint);
      return { refresh: () => Shell.refresh("sources") };
    },
  });

  // ======================================================================== Security
  Shell.register({
    id: "security", title: "Security", icon: "security",
    mount(root) {
      const body = el("div", { class: "stack" }, ui.skeleton(6));
      root.append(header("Security", "Read-only view of identities, access control and the source policy. Secret values are never shown."), body);
      let loaded = false;
      async function load() {
        try {
          const d = await adm("/api/v1/admin/security");
          body.replaceChildren(
            el("div", { class: "grid-2" },
              ui.section("Tokens", ui.table([{ label: "Role" }, { label: "Variable" }, { label: "State" }],
                d.tokens.map((t) => el("tr", {}, el("th", { scope: "row", text: t.role }), el("td", { class: "mono", text: t.env }),
                  el("td", {}, ui.badge(t.set ? "ok" : "off", t.set ? "set" : "not set")))), { caption: "Token variables" })),
              ui.section("Network", ui.kv([["Listen", d.network.host + ":" + d.network.port],
                ["API token required", d.network.api_token_required ? "yes" : "no (loopback only)"],
                ["Allowed origins", d.network.allowed_origins.join(", ") || "none (loopback names only)"],
                ["Rate limit", d.network.rate_limit_per_minute ? d.network.rate_limit_per_minute + " requests/min per IP" : "disabled"],
                ["Max body", LR.formatBytes(d.network.max_body_bytes)]]))),
            el("div", { class: "grid-2" },
              ui.section("Groups and users",
                el("p", {}, "Default groups: ", ...d.default_groups.map((g) => ui.badge("off", g))),
                el("div", { class: "chips" }, ...d.groups.map((g) => ui.badge("off", g))),
                d.users.length ? ui.table([{ label: "User" }, { label: "Groups" }, { label: "Admin" }, { label: "Token" }],
                  d.users.map((u) => el("tr", {}, el("th", { scope: "row", text: u.name }), el("td", { text: u.groups.join(", ") }),
                    el("td", { text: u.admin ? "yes" : "no" }), el("td", {}, u.token ? ui.badge(u.token.set ? "ok" : "off", u.token.env) : "—"))), { caption: "Users" })
                  : el("p", { class: "muted", text: "No security.users table: every API token principal gets the default groups." })),
              ui.section("Source policy",
                el("p", { class: "muted", text: "Directories that can be added from the Sources app." }),
                el("h4", { class: "sub-title", text: "Allowed roots" }),
                d.policy.source_roots.length ? el("ul", { class: "path-list" }, ...d.policy.source_roots.map((p) => el("li", { class: "mono", text: p })))
                  : el("p", { class: "muted", text: "Any directory readable by the service (security.source_roots is empty)." }),
                el("h4", { class: "sub-title", text: "Denied paths" }),
                el("ul", { class: "path-list" }, ...d.policy.denied_source_paths.map((p) => el("li", { class: "mono", text: p }))))),
            ui.section("Collection access", ui.table([{ label: "Collection" }, { label: "Groups" }, { label: "Defined in" }],
              d.collections.map((c) => el("tr", {}, el("th", { scope: "row", text: c.name }), el("td", {}, ...c.groups.map((g) => ui.badge("off", g))),
                el("td", { text: c.managed_by === "config" ? "config.toml" : "sources file (admin UI)" }))), { caption: "Collection ACL" })));
        } catch (err) {
          body.replaceChildren(ui.error(err, load));
        }
      }
      return { show() { if (!loaded) { loaded = true; load(); } }, refresh: load };
    },
  });
})();
