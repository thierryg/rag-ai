/* local-rag — webchat: SSE streaming via fetch + ReadableStream, clickable citations. */
"use strict";

(() => {
  const { el, api, renderMarkdown } = LR;
  const $ = (id) => document.getElementById(id);
  const HISTORY_KEY = "localrag.history";
  const MAX_HISTORY = 50;

  let history = loadHistory();
  let controller = null;

  function loadHistory() {
    try { return JSON.parse(sessionStorage.getItem(HISTORY_KEY) || "[]"); } catch (_) { return []; }
  }
  function saveHistory() {
    try { sessionStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(-MAX_HISTORY))); } catch (_) { /* quota */ }
  }

  function announce(text) { $("status").textContent = text; }

  function setConn(text, kind) {
    const pill = $("conn");
    pill.textContent = text;
    pill.className = "pill " + (kind || "");
  }

  // -- collections ------------------------------------------------------------
  async function loadCollections() {
    const box = $("collections");
    try {
      const data = await api("/api/v1/collections");
      box.replaceChildren();
      if (!data.collections.length) {
        box.append(el("p", { class: "muted", text: "No accessible collection." }));
      }
      for (const c of data.collections) {
        const id = "coll-" + c.name.replace(/[^\w-]/g, "_");
        box.append(el("div", { class: "check" },
          el("input", { type: "checkbox", id, value: c.name, name: "collection" }),
          el("label", { for: id }, c.name, " ",
             el("span", { class: "muted", text: LR.formatNumber(c.chunks) + " chunks" }))));
      }
      setConn("connected", "ok");
    } catch (err) {
      box.replaceChildren(el("p", { class: "muted", text: "Unavailable: " + err.message }));
      if (err.status === 401) { setConn("token required", "warn"); openTokenDialog(); }
      else setConn("offline", "err");
    }
  }

  function selectedCollections() {
    return [...document.querySelectorAll("#collections input:checked")].map((i) => i.value);
  }

  // -- message rendering --------------------------------------------------------
  function sourceLabel(s) { return s.citation || (s.collection + ":" + s.path); }

  function renderSources(container, sources) {
    container.replaceChildren();
    if (!sources || !sources.length) return;
    container.append(el("h3", { text: "Sources" }));
    const list = el("ol", { class: "sources" });
    sources.forEach((s, i) => {
      list.append(el("li", {},
        el("button", { type: "button", class: "source-link", onclick: () => openSource(s, i + 1),
                       "aria-label": "Open source " + (i + 1) + ": " + sourceLabel(s) },
           el("span", { class: "num", text: "[" + (i + 1) + "]" }), " ",
           el("span", { class: "path", text: sourceLabel(s) })),
        s.heading ? el("span", { class: "muted heading", text: s.heading }) : null));
    });
    container.append(list);
  }

  function renderAnswer(body, entry) {
    const opts = {
      hasSource: (n) => n >= 1 && n <= (entry.sources || []).length,
      onCitation: (n) => openSource(entry.sources[n - 1], n),
    };
    body.replaceChildren(renderMarkdown(entry.answer, opts));
  }

  function addExchange(entry) {
    $("empty").hidden = true;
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
    $("log").append(q, a);
    const view = { body, sources, meta, root: a, copy };
    paint(view, entry);
    return view;
  }

  function paint(view, entry) {
    if (entry.error) {
      view.body.replaceChildren(el("p", { class: "error-text", text: entry.error }));
      if (entry.answer) view.body.prepend(renderMarkdown(entry.answer));
      view.root.classList.add("error");
    } else if (!entry.answer && entry.pending) {
      view.body.replaceChildren(el("p", { class: "muted typing", text: entry.sources && entry.sources.length ? "Generating the answer…" : "Retrieving passages…" }));
    } else {
      renderAnswer(view.body, entry);
    }
    renderSources(view.sources, entry.sources);
    const bits = [];
    if (entry.model) bits.push(entry.model);
    if (entry.latency_s !== undefined) bits.push(entry.latency_s + " s");
    if (entry.stopped) bits.push("stopped");
    view.meta.textContent = bits.join(" · ");
    view.copy.hidden = !entry.answer;
  }

  function renderHistoryList() {
    const ol = $("history");
    ol.replaceChildren();
    history.forEach((h, i) => {
      ol.append(el("li", {}, el("button", {
        type: "button", class: "history-item", title: h.question,
        onclick: () => {
          const nodes = document.querySelectorAll("#log .msg.user");
          if (nodes[i]) { nodes[i].scrollIntoView({ behavior: "smooth", block: "start" }); }
        },
      }, h.question.length > 70 ? h.question.slice(0, 70) + "…" : h.question)));
    });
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

  // -- source -------------------------------------------------------------------
  async function openSource(s, n) {
    const dlg = $("source-dialog");
    $("source-title").textContent = "[" + n + "] " + sourceLabel(s);
    $("source-body").textContent = "Loading…";
    if (!dlg.open) dlg.showModal();
    const q = new URLSearchParams({ collection: s.collection, path: s.path,
                                    start: String(s.start_line), end: String(s.end_line) });
    try {
      const data = await api("/api/v1/source?" + q.toString());
      $("source-body").textContent = data.text || "(vide)";
    } catch (err) {
      $("source-body").textContent = "Read denied or failed: " + err.message;
    }
    $("source-body").focus();
  }

  // -- sending and SSE streaming ---------------------------------------------------
  async function* sseEvents(resp, signal) {
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buffer.indexOf("\n\n")) >= 0) {
          const raw = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          let event = "message", data = "";
          for (const line of raw.split("\n")) {
            if (line.startsWith("event:")) event = line.slice(6).trim();
            else if (line.startsWith("data:")) data += line.slice(5).trim();
          }
          if (data) yield { event, data: JSON.parse(data) };
        }
        if (signal.aborted) break;
      }
    } finally {
      reader.releaseLock();
    }
  }

  async function ask(question) {
    const entry = { question, collections: selectedCollections(), answer: "", sources: [], pending: true,
                    ts: Date.now() };
    history.push(entry);
    renderHistoryList();
    const view = addExchange(entry);
    view.root.scrollIntoView({ behavior: "smooth", block: "end" });
    controller = new AbortController();
    busy(true);
    announce("Question sent, answer in progress");
    let frame = 0;
    const repaint = () => { if (!frame) frame = requestAnimationFrame(() => { frame = 0; paint(view, entry); }); };
    try {
      const resp = await api("/api/v1/ask", {
        method: "POST", raw: true, signal: controller.signal,
        headers: { Accept: "text/event-stream" },
        body: { question, collections: entry.collections.length ? entry.collections : undefined, stream: true },
      });
      for await (const { event, data } of sseEvents(resp, controller.signal)) {
        if (event === "sources") { entry.sources = data.sources || []; }
        else if (event === "delta") { entry.answer += data.text || ""; }
        else if (event === "done") { entry.model = data.model; entry.latency_s = data.latency_s; }
        else if (event === "error") { entry.error = "Error: " + (data.message || data.code); }
        repaint();
      }
    } catch (err) {
      if (err.name === "AbortError") entry.stopped = true;
      else {
        entry.error = "Error " + (err.status || "") + ": " + err.message;
        if (err.status === 401) openTokenDialog();
      }
    } finally {
      entry.pending = false;
      if (frame) { cancelAnimationFrame(frame); frame = 0; }
      if (!entry.answer && !entry.error && entry.stopped) entry.answer = "_(stopped)_";
      paint(view, entry);
      saveHistory();
      busy(false);
      controller = null;
      announce(entry.error ? "Error while answering" : entry.stopped ? "Answer stopped" : "Answer complete");
    }
  }

  function busy(on) {
    $("send").disabled = on;
    $("stop").hidden = !on;
    $("question").setAttribute("aria-busy", on ? "true" : "false");
    if (!on) $("question").focus();
  }

  // -- token ----------------------------------------------------------------------
  function openTokenDialog() {
    const dlg = $("token-dialog");
    $("token-input").value = LR.getToken("api");
    if (!dlg.open) dlg.showModal();
    $("token-input").focus();
  }

  // -- startup -------------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", () => {
    LR.adoptDemoToken("api");
    window.addEventListener("hashchange", () => { LR.adoptDemoToken("api"); loadCollections(); });
    for (const h of history) addExchange(h);
    renderHistoryList();

    $("composer").addEventListener("submit", (ev) => {
      ev.preventDefault();
      const q = $("question").value.trim();
      if (!q || controller) return;
      $("question").value = "";
      ask(q);
    });
    $("question").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
        ev.preventDefault();
        $("composer").requestSubmit();
      }
    });
    $("stop").addEventListener("click", () => { if (controller) controller.abort(); });
    $("clear-history").addEventListener("click", () => {
      history = []; saveHistory(); renderHistoryList();
      document.querySelectorAll("#log .msg").forEach((n) => n.remove());
      $("empty").hidden = false;
    });
    $("source-close").addEventListener("click", () => $("source-dialog").close());
    $("token-btn").addEventListener("click", openTokenDialog);
    $("token-clear").addEventListener("click", () => {
      LR.setToken("api", ""); $("token-input").value = ""; $("token-dialog").close(); loadCollections();
    });
    $("token-form").addEventListener("submit", () => {
      LR.setToken("api", $("token-input").value.trim());
      loadCollections();
    });
    loadCollections();
    $("question").focus();
  });
})();
