/* local-rag — helpers shared by the webchat and the admin UI.
 *
 * Security rules:
 *  - no text coming from the server or the model is ever injected through innerHTML:
 *    everything goes through textContent / createElement (in-house Markdown renderer below);
 *  - tokens are stored in sessionStorage only (cleared when the tab closes);
 *  - the demo token passed in the URL (#token=...) is only accepted on loopback.
 */
"use strict";

const LR = (() => {
  const LOOPBACK = new Set(["127.0.0.1", "localhost", "[::1]", "::1"]);
  const KEYS = { api: "localrag.apiToken", admin: "localrag.adminToken" };

  function getToken(kind) {
    try { return sessionStorage.getItem(KEYS[kind]) || ""; } catch (_) { return ""; }
  }

  function setToken(kind, value) {
    try {
      if (value) sessionStorage.setItem(KEYS[kind], value);
      else sessionStorage.removeItem(KEYS[kind]);
    } catch (_) { /* storage unavailable: token not kept */ }
  }

  /* Local demo: http://127.0.0.1:8780/admin#token=... ; the fragment is never
   * sent to the server and is removed from the address bar. */
  function adoptDemoToken(kind) {
    if (!location.hash.startsWith("#token=")) return;
    const value = decodeURIComponent(location.hash.slice(7));
    history.replaceState(null, "", location.pathname + location.search);
    if (LOOPBACK.has(location.hostname) && value) setToken(kind, value);
  }

  class ApiError extends Error {
    constructor(status, code, message, details) {
      super(message);
      this.status = status; this.code = code; this.details = details;
    }
  }

  async function api(path, opts = {}) {
    const { kind = "api", method = "GET", body, signal, raw = false, headers = {}, text } = opts;
    const h = Object.assign({ Accept: "application/json" }, headers);
    const token = getToken(kind);
    if (token) h.Authorization = "Bearer " + token;
    let payload;
    if (text !== undefined) { payload = text; h["Content-Type"] = "text/plain; charset=utf-8"; }
    else if (body !== undefined) { payload = JSON.stringify(body); h["Content-Type"] = "application/json"; }
    const resp = await fetch(path, { method, headers: h, body: payload, signal, credentials: "omit",
                                     cache: "no-store" });
    if (!resp.ok) {
      let err = { message: resp.status + " " + resp.statusText, code: "http_error" };
      try { const j = await resp.json(); if (j && j.error) err = j.error; } catch (_) { /* non-JSON body */ }
      throw new ApiError(resp.status, err.code, err.message, err.details);
    }
    return raw ? resp : resp.json();
  }

  /* DOM building without HTML: el("p", {class: "x"}, "text", child...). */
  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
    for (const c of children.flat()) {
      if (c === undefined || c === null || c === false) continue;
      node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return node;
  }

  function safeHttpUrl(href) {
    try {
      const u = new URL(href);
      return (u.protocol === "http:" || u.protocol === "https:") ? u.href : null;
    } catch (_) { return null; }
  }

  /* Inline elements: `code`, **bold**, [text](http...), citations [n]. */
  const INLINE = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*)|(\[([^\]\n]{1,200})\]\((https?:\/\/[^\s)]+)\))|(\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\])/g;

  function renderInline(text, opts) {
    const frag = document.createDocumentFragment();
    let last = 0;
    INLINE.lastIndex = 0;
    let m;
    while ((m = INLINE.exec(text)) !== null) {
      if (m.index > last) frag.append(document.createTextNode(text.slice(last, m.index)));
      if (m[1]) frag.append(el("code", { text: m[1].slice(1, -1) }));
      else if (m[2]) frag.append(el("strong", { text: m[2].slice(2, -2) }));
      else if (m[3]) {
        const href = safeHttpUrl(m[5]);
        frag.append(href ? el("a", { href, rel: "noopener noreferrer", target: "_blank", text: m[4] })
                         : document.createTextNode(m[0]));
      } else if (m[6]) {
        const nums = m[7].split(",").map((s) => parseInt(s.trim(), 10));
        const span = el("span", { class: "cites" });
        span.append("[");
        nums.forEach((n, i) => {
          if (i) span.append(", ");
          if (opts && opts.onCitation && opts.hasSource && opts.hasSource(n)) {
            span.append(el("button", { type: "button", class: "cite", "data-n": n,
                                       "aria-label": "Open source " + n,
                                       onclick: () => opts.onCitation(n) }, String(n)));
          } else span.append(String(n));
        });
        span.append("]");
        frag.append(span);
      }
      last = INLINE.lastIndex;
    }
    if (last < text.length) frag.append(document.createTextNode(text.slice(last)));
    return frag;
  }

  /* Minimal, safe Markdown: code blocks, lists, headings, paragraphs. */
  function renderMarkdown(text, opts) {
    const root = document.createDocumentFragment();
    const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
    let para = null, list = null, code = null, blank = false;
    const close = () => { para = null; list = null; };
    for (const line of lines) {
      if (code) {
        if (/^\s*```/.test(line)) { code = null; continue; }
        code.textContent += (code.textContent ? "\n" : "") + line;
        continue;
      }
      const fence = line.match(/^\s*```\s*([\w+-]*)/);
      if (fence) {
        close();
        code = el("code", fence[1] ? { "data-lang": fence[1] } : {});
        root.append(el("pre", {}, code));
        continue;
      }
      if (!line.trim()) { para = null; blank = true; continue; }   // a list survives a blank line
      const wasBlank = blank;
      blank = false;
      const heading = line.match(/^#{1,6}\s+(.*)$/);
      if (heading) { close(); root.append(el("p", { class: "md-h" }, renderInline(heading[1], opts))); continue; }
      const ul = line.match(/^\s*[-*•]\s+(.*)$/);
      const ol = line.match(/^\s*\d{1,3}[.)]\s+(.*)$/);
      if (ul || ol) {
        const tag = ul ? "ul" : "ol";
        if (!list || list.tagName.toLowerCase() !== tag) {
          para = null;
          const start = ol ? parseInt(line.trim(), 10) : 1;
          list = el(tag, ol && start > 1 ? { start } : {});
          root.append(list);
        }
        list.append(el("li", {}, renderInline((ul || ol)[1], opts)));
        continue;
      }
      if (list && !wasBlank && list.lastElementChild) {         // continuation of a list item
        list.lastElementChild.append(el("br"), renderInline(line, opts));
        continue;
      }
      list = null;
      if (!para) { para = el("p"); root.append(para); }
      else para.append(el("br"));
      para.append(renderInline(line, opts));
    }
    return root;
  }

  function formatNumber(n) { return new Intl.NumberFormat("en-US").format(n || 0); }

  /* "12 s ago", "3 min ago"... from a Unix timestamp in seconds. */
  function relTime(ts) {
    if (!ts) return "never";
    const d = Math.max(0, Date.now() / 1000 - ts);
    if (d < 5) return "just now";
    if (d < 60) return Math.round(d) + " s ago";
    if (d < 3600) return Math.round(d / 60) + " min ago";
    if (d < 86400) return Math.round(d / 3600) + " h ago";
    return Math.round(d / 86400) + " d ago";
  }

  function isoTime(ts) { return ts ? new Date(ts * 1000).toISOString().replace(".000", "") : ""; }

  function formatBytes(n) {
    if (n === null || n === undefined) return "—";
    const units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let i = 0, v = Number(n);
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
    return (i ? v.toFixed(1) : String(v)) + " " + units[i];
  }

  /* Server-Sent Events read from a fetch() response (EventSource cannot send a
   * POST body or an Authorization header). Yields {event, data, id}. */
  async function* sseEvents(resp, signal) {
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n?/g, "\n");
        let idx;
        while ((idx = buffer.indexOf("\n\n")) >= 0) {
          const raw = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          let event = "message", data = "", id = null;
          for (const line of raw.split("\n")) {
            if (line.startsWith("event:")) event = line.slice(6).trim();
            else if (line.startsWith("data:")) data += line.slice(5).trim();
            else if (line.startsWith("id:")) id = line.slice(3).trim();
          }
          if (data) yield { event, data: JSON.parse(data), id };
        }
        if (signal && signal.aborted) break;
      }
    } finally {
      reader.releaseLock();
    }
  }

  /* -- shared chat component (webchat page and admin "Search & Chat" app) ---- */

  function sourceLabel(s) { return s.citation || (s.collection + ":" + s.path); }

  /* Source viewer bound to a <dialog> with a title and a <pre> body. */
  function createSourceViewer({ dialog, title, body, kind = "api" }) {
    return {
      async open(s, n) {
        title.textContent = (n ? "[" + n + "] " : "") + sourceLabel(s);
        body.textContent = "Loading…";
        if (!dialog.open) dialog.showModal();
        const q = new URLSearchParams({ collection: s.collection, path: s.path,
                                        start: String(s.start_line), end: String(s.end_line) });
        try {
          const data = await api("/api/v1/source?" + q.toString(), { kind });
          body.textContent = data.text || "(empty)";
        } catch (err) {
          body.textContent = "Read denied or failed: " + err.message;
        }
        body.focus();
      },
    };
  }

  function renderSources(container, sources, onOpen) {
    container.replaceChildren();
    if (!sources || !sources.length) return;
    container.append(el("h3", { text: "Sources" }));
    const list = el("ol", { class: "sources" });
    sources.forEach((s, i) => {
      list.append(el("li", {},
        el("button", { type: "button", class: "source-link", onclick: () => onOpen(s, i + 1),
                       "aria-label": "Open source " + (i + 1) + ": " + sourceLabel(s) },
           el("span", { class: "num", text: "[" + (i + 1) + "]" }), " ",
           el("span", { class: "path", text: sourceLabel(s) })),
        s.heading ? el("span", { class: "muted heading", text: s.heading }) : null));
    });
    container.append(list);
  }

  /* Conversation bound to a log element. Options:
   *   kind: token kind ("api" or "admin"); log, empty: elements;
   *   viewer: createSourceViewer(...); announce(text); onAuthError(err);
   *   onBusy(bool); onHistory(entries); historyKey: sessionStorage key or null. */
  function createChat(opts) {
    const { kind = "api", log, empty, viewer, historyKey = null } = opts;
    const announce = opts.announce || (() => {});
    const MAX_HISTORY = 50;
    let history = [];
    let controller = null;
    if (historyKey) {
      try { history = JSON.parse(sessionStorage.getItem(historyKey) || "[]"); } catch (_) { history = []; }
    }
    const save = () => {
      if (!historyKey) return;
      try { sessionStorage.setItem(historyKey, JSON.stringify(history.slice(-MAX_HISTORY))); } catch (_) { /* quota */ }
    };
    const notifyHistory = () => { if (opts.onHistory) opts.onHistory(history); };

    function paint(view, entry) {
      if (entry.error) {
        view.body.replaceChildren(el("p", { class: "error-text", text: entry.error }));
        if (entry.answer) view.body.prepend(renderMarkdown(entry.answer));
        view.root.classList.add("error");
      } else if (!entry.answer && entry.pending) {
        view.body.replaceChildren(el("p", { class: "muted typing",
          text: entry.sources && entry.sources.length ? "Generating the answer…" : "Retrieving passages…" }));
      } else {
        view.body.replaceChildren(renderMarkdown(entry.answer, {
          hasSource: (n) => n >= 1 && n <= (entry.sources || []).length,
          onCitation: (n) => viewer.open(entry.sources[n - 1], n),
        }));
      }
      renderSources(view.sources, entry.sources, (s, n) => viewer.open(s, n));
      const bits = [];
      if (entry.model) bits.push(entry.model);
      if (entry.latency_s !== undefined) bits.push(entry.latency_s + " s");
      if (entry.stopped) bits.push("stopped");
      view.meta.textContent = bits.join(" · ");
      view.copy.hidden = !entry.answer;
    }

    async function copyAnswer(entry, button) {
      const lines = [entry.answer || ""];
      if (entry.sources && entry.sources.length) {
        lines.push("", "Sources:");
        entry.sources.forEach((s, i) => lines.push("[" + (i + 1) + "] " + sourceLabel(s)));
      }
      try {
        await navigator.clipboard.writeText(lines.join("\n"));
        button.textContent = "Copied";
        announce("Answer copied to the clipboard");
      } catch (_) {
        button.textContent = "Copy failed";
      }
      setTimeout(() => { button.textContent = "Copy"; }, 1500);
    }

    function addExchange(entry) {
      if (empty) empty.hidden = true;
      const q = el("div", { class: "msg user" },
        el("div", { class: "who", text: "You" }),
        el("div", { class: "bubble" }, el("p", { class: "plain", text: entry.question })),
        entry.collections && entry.collections.length
          ? el("div", { class: "meta", text: "Collections: " + entry.collections.join(", ") }) : null);
      const body = el("div", { class: "answer-body" });
      const sources = el("div", { class: "answer-sources" });
      const meta = el("div", { class: "meta" });
      const copy = el("button", { type: "button", class: "ghost small", text: "Copy",
                                  onclick: () => copyAnswer(entry, copy) });
      const a = el("div", { class: "msg assistant" + (entry.error ? " error" : "") },
        el("div", { class: "who", text: "local-rag" }),
        el("div", { class: "bubble" }, body, sources),
        el("div", { class: "msg-actions" }, meta, copy));
      log.append(q, a);
      const view = { body, sources, meta, root: a, copy, question: q };
      paint(view, entry);
      return view;
    }

    async function ask(question, collections) {
      const entry = { question, collections: collections || [], answer: "", sources: [], pending: true,
                      ts: Date.now() };
      history.push(entry);
      notifyHistory();
      const view = addExchange(entry);
      view.root.scrollIntoView({ behavior: "smooth", block: "end" });
      controller = new AbortController();
      if (opts.onBusy) opts.onBusy(true);
      announce("Question sent, answer in progress");
      let frame = 0;
      const repaint = () => { if (!frame) frame = requestAnimationFrame(() => { frame = 0; paint(view, entry); }); };
      try {
        const resp = await api("/api/v1/ask", {
          kind, method: "POST", raw: true, signal: controller.signal,
          headers: { Accept: "text/event-stream" },
          body: { question, collections: entry.collections.length ? entry.collections : undefined, stream: true },
        });
        for await (const { event, data } of sseEvents(resp, controller.signal)) {
          if (event === "sources") entry.sources = data.sources || [];
          else if (event === "delta") entry.answer += data.text || "";
          else if (event === "done") { entry.model = data.model; entry.latency_s = data.latency_s; }
          else if (event === "error") entry.error = "Error: " + (data.message || data.code);
          repaint();
        }
      } catch (err) {
        if (err.name === "AbortError") entry.stopped = true;
        else {
          entry.error = "Error " + (err.status || "") + ": " + err.message;
          if (err.status === 401 && opts.onAuthError) opts.onAuthError(err);
        }
      } finally {
        entry.pending = false;
        if (frame) { cancelAnimationFrame(frame); frame = 0; }
        if (!entry.answer && !entry.error && entry.stopped) entry.answer = "_(stopped)_";
        paint(view, entry);
        save();
        controller = null;
        if (opts.onBusy) opts.onBusy(false);
        announce(entry.error ? "Error while answering" : entry.stopped ? "Answer stopped" : "Answer complete");
      }
    }

    function restore() { for (const h of history) addExchange(h); notifyHistory(); }
    function clear() {
      history = []; save(); notifyHistory();
      log.querySelectorAll(".msg").forEach((n) => n.remove());
      if (empty) empty.hidden = false;
    }
    function scrollTo(i) {
      const nodes = log.querySelectorAll(".msg.user");
      if (nodes[i]) nodes[i].scrollIntoView({ behavior: "smooth", block: "start" });
    }
    return { ask, restore, clear, scrollTo, stop: () => { if (controller) controller.abort(); },
             busy: () => controller !== null, history: () => history };
  }

  return { getToken, setToken, adoptDemoToken, api, ApiError, el, renderMarkdown, formatNumber,
           relTime, isoTime, formatBytes, sseEvents, sourceLabel, renderSources, createSourceViewer,
           createChat };
})();
