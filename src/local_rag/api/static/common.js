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

  return { getToken, setToken, adoptDemoToken, api, ApiError, el, renderMarkdown, formatNumber };
})();
