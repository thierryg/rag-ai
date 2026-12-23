/* local-rag — webchat: SSE streaming via fetch + ReadableStream, clickable citations.
 * The conversation logic lives in common.js (LR.createChat), shared with the admin shell. */
"use strict";

(() => {
  const { el, api } = LR;
  const $ = (id) => document.getElementById(id);
  let chat = null;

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

  function renderHistoryList(history) {
    const ol = $("history");
    ol.replaceChildren();
    history.forEach((h, i) => {
      ol.append(el("li", {}, el("button", {
        type: "button", class: "history-item", title: h.question, onclick: () => chat.scrollTo(i),
      }, h.question.length > 70 ? h.question.slice(0, 70) + "…" : h.question)));
    });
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
    const viewer = LR.createSourceViewer({ dialog: $("source-dialog"), title: $("source-title"),
                                           body: $("source-body"), kind: "api" });
    chat = LR.createChat({ kind: "api", log: $("log"), empty: $("empty"), viewer, announce,
                           historyKey: "localrag.history", onBusy: busy, onHistory: renderHistoryList,
                           onAuthError: openTokenDialog });
    window.addEventListener("hashchange", () => { LR.adoptDemoToken("api"); loadCollections(); });
    chat.restore();

    $("composer").addEventListener("submit", (ev) => {
      ev.preventDefault();
      const q = $("question").value.trim();
      if (!q || chat.busy()) return;
      $("question").value = "";
      chat.ask(q, selectedCollections());
    });
    $("question").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
        ev.preventDefault();
        $("composer").requestSubmit();
      }
    });
    $("stop").addEventListener("click", () => chat.stop());
    $("clear-history").addEventListener("click", () => chat.clear());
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
