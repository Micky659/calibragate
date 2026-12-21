"""Browser labeller: `cg label BASE PR --web` serves the drawn items on http://127.0.0.1:7801.

Blind by construction: the page never receives which version an answer came from or what the AI grader said.
Keys: p pass, f fail, ? unsure, j / k next / previous, n focus the note. Every answer is appended to the labels
file the moment it is given, so closing the tab loses nothing; items left open count as skipped (worst case both
ways) until they are graded.
"""

from __future__ import annotations

import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .labels import Label, append_labels, trajectory

PORT = 7801


def _items(queue: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for i, q in enumerate(queue):
        t = q["trace"]
        out.append({"i": i, "case": t.case_id, "input": t.input if isinstance(t.input, str) else
                    json.dumps(t.input, ensure_ascii=False, indent=1), "expected": t.expected,
                    "steps": trajectory(t, limit=20), "output": t.output_text or f"(no output) {t.error or ''}"})
    return out


class LabelSession:
    def __init__(self, queue: list[dict[str, Any]], out_path: str | Path, by: str = ""):
        self.queue, self.out_path, self.by = queue, out_path, by
        self.answers: dict[int, str] = {}
        self.lock = threading.Lock()
        self.finished = threading.Event()

    def answer(self, i: int, choice: str, note: str = "") -> dict[str, Any]:
        if choice not in ("p", "f", "?") or not 0 <= i < len(self.queue):
            raise ValueError("bad label")
        q = self.queue[i]
        t = q["trace"]
        human = None if choice == "?" else int(choice == "p")
        with self.lock:
            append_labels(self.out_path, [Label(key=t.item_key, human=human, case_id=t.case_id, repeat=t.repeat,
                                                run_id=q["run_id"], pi=q["pi"], input=t.input, output=t.output_text,
                                                expected=t.expected, note=note, by=self.by, ts=time.time(),
                                                status="unsure" if human is None else "labelled")])
            self.answers[i] = choice
        return {"done": len(self.answers), "total": len(self.queue)}


def _handler(session: LabelSession) -> type[BaseHTTPRequestHandler]:
    items = _items(session.queue)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; "
                                                        "script-src 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/items":
                self._send(200, json.dumps({"items": items, "answers": session.answers}).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            port = int(self.server.server_address[1])  # type: ignore[index]
            if self.headers.get("Origin") not in (None, f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
                self._send(403, b"cross-origin", "text/plain")  # no other site may post labels into this file
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            if self.path == "/api/label":
                try:
                    res = session.answer(int(body["i"]), str(body["choice"]), str(body.get("note", ""))[:2000])
                except (KeyError, ValueError) as exc:
                    self._send(400, str(exc).encode(), "text/plain")
                    return
                self._send(200, json.dumps(res).encode(), "application/json")
            elif self.path == "/api/finish":
                self._send(200, b"{}", "application/json")
                session.finished.set()
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


def serve(queue: list[dict[str, Any]], out_path: str | Path, by: str = "", port: int = PORT, open_browser: bool = True,
          block: bool = True) -> tuple[ThreadingHTTPServer, LabelSession]:
    session = LabelSession(queue, out_path, by)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), _handler(session))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    if open_browser:
        webbrowser.open(url)
    if block:
        try:
            session.finished.wait()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.shutdown()
    return httpd, session


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CalibraGate · grade answers</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' rx='4' fill='%231d1e20'/%3E%3Cpath d='M4 8.5l2.5 2.5L12 5.5' stroke='%23eef0f3' stroke-width='2' fill='none'/%3E%3C/svg%3E">
<style>
  :root {
    --paper: #eef0f3; --card: #ffffff; --ink: #16181d; --muted: #555b66; --line: #d6dae1;
    --ref: #1f4f8f; --ref-bg: #eaf0f8; --pass: #1d6b3f; --pass-bg: #e3f1e8; --fail: #a3261d; --fail-bg: #f8e6e3;
    --unsure: #7a5a00; --unsure-bg: #f6eed6; --focus: #1f4f8f;
    --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
    --sans: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; background: var(--paper); color: var(--ink); font: 16px/1.55 var(--sans); }
  header { position: sticky; top: 0; z-index: 2; background: var(--paper); border-bottom: 1px solid var(--line); }
  .bar { max-width: 1180px; margin: 0 auto; padding: 14px 24px; display: flex; gap: 16px; align-items: center; }
  .brand { font-weight: 650; letter-spacing: -0.01em; }
  .brand span { color: var(--muted); font-weight: 450; }
  .progress { flex: 1; height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; }
  .progress i { display: block; height: 100%; width: 0; background: var(--ink); transition: width .25s ease; }
  .keys { display: inline-flex; gap: 6px; align-items: center; font-size: 14px; color: var(--muted);
          min-height: 32px; cursor: pointer; white-space: nowrap; }
  .keys input { width: 18px; height: 18px; accent-color: var(--ink); }
  .count { font-variant-numeric: tabular-nums; color: var(--muted); font-size: 14px; white-space: nowrap; }
  main { max-width: 1180px; margin: 0 auto; padding: 22px 24px 140px; }
  .meta { display: flex; gap: 12px; align-items: baseline; margin-bottom: 14px; color: var(--muted); font-size: 14px; }
  .meta b { color: var(--ink); font-weight: 600; font-family: var(--mono); font-size: 13px; }
  .grid { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 18px; align-items: start; }
  section { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; }
  section + section { margin-top: 14px; }
  h2 { margin: 0 0 8px; font-size: 12px; letter-spacing: .08em; text-transform: uppercase; color: var(--muted);
       font-weight: 600; }
  .ref { background: var(--ref-bg); border-color: #c9d7ea; }
  .ref h2 { color: var(--ref); }
  .text { white-space: pre-wrap; overflow-wrap: anywhere; }
  .answer .text { font-size: 17px; }
  details summary { cursor: pointer; color: var(--muted); font-size: 14px; }
  details ol { margin: 10px 0 0; padding-left: 22px; font: 13px/1.6 var(--mono); color: var(--ink); }
  details li { overflow-wrap: anywhere; }
  textarea { width: 100%; min-height: 64px; margin-top: 6px; border: 1px solid var(--line); border-radius: 8px;
             padding: 10px 12px; font: 15px/1.5 var(--sans); background: #fff; color: var(--ink); resize: vertical; }
  textarea:focus, button:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }
  .state { display: inline-block; margin-left: auto; padding: 2px 10px; border-radius: 999px; font-size: 13px;
           font-weight: 600; }
  .state.p { background: var(--pass-bg); color: var(--pass); }
  .state.f { background: var(--fail-bg); color: var(--fail); }
  .state.q { background: var(--unsure-bg); color: var(--unsure); }
  footer { position: fixed; bottom: 0; left: 0; right: 0; background: rgba(238, 240, 243, .96);
           border-top: 1px solid var(--line); backdrop-filter: blur(6px); }
  .actions { max-width: 1180px; margin: 0 auto; padding: 14px 24px; display: flex; gap: 10px; align-items: center; }
  button { font: 600 15px/1 var(--sans); border-radius: 9px; border: 1px solid var(--line); background: var(--card);
           color: var(--ink); padding: 13px 18px; min-height: 46px; cursor: pointer; display: inline-flex; gap: 10px;
           align-items: center; }
  button kbd { font: 12px/1 var(--mono); padding: 3px 6px; border-radius: 4px; background: rgba(0,0,0,.06); }
  .b-pass { background: var(--pass); border-color: var(--pass); color: #fff; }
  .b-fail { background: var(--fail); border-color: var(--fail); color: #fff; }
  .b-pass kbd, .b-fail kbd { background: rgba(0,0,0,.28); color: #fff; }
  .b-unsure { color: var(--unsure); border-color: #e3d3a1; background: var(--unsure-bg); }
  .spacer { flex: 1; }
  .hint { color: var(--muted); font-size: 13px; }
  .done { max-width: 560px; margin: 12vh auto; text-align: center; }
  .done h1 { font-size: 28px; letter-spacing: -0.02em; margin: 0 0 8px; }
  .done p { color: var(--muted); }
  @media (max-width: 760px) {
    .bar, main, .actions { padding-left: 14px; padding-right: 14px; }
    .brand span, .hint { display: none; }
    .grid { grid-template-columns: 1fr; }
    .actions { flex-wrap: wrap; }
    .actions .grade { flex: 1 1 30%; justify-content: center; padding: 12px 8px; }
    .actions .nav { flex: 1 1 45%; justify-content: center; }
    .spacer { display: none; }
    button kbd { display: none; }
    main { padding-bottom: 170px; }
  }
  @media (prefers-reduced-motion: reduce) { .progress i { transition: none; } }
</style>
</head>
<body>
<header><div class="bar">
  <div class="brand">CalibraGate <span>· blind grading</span></div>
  <div class="progress" aria-hidden="true"><i id="prog"></i></div>
  <div class="count" id="count" aria-live="polite">loading…</div>
  <label class="keys"><input type="checkbox" id="keys" checked> Shortcuts</label>
</div></header>
<main id="main"></main>
<footer><div class="actions" id="actions">
  <button class="grade b-pass" data-c="p">Pass <kbd>P</kbd></button>
  <button class="grade b-fail" data-c="f">Fail <kbd>F</kbd></button>
  <button class="grade b-unsure" data-c="?">Unsure <kbd>?</kbd></button>
  <span class="spacer"></span>
  <span class="hint">You never see which version wrote it, or what the AI grader said.</span>
  <button class="nav" id="prev">Previous <kbd>K</kbd></button>
  <button class="nav" id="next">Next <kbd>J</kbd></button>
</div></footer>
<script>
const S = { items: [], answers: {}, at: 0 };
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const LABEL = { p: ["Pass", "p"], f: ["Fail", "f"], "?": ["Unsure", "q"] };

function render() {
  const n = S.items.length, done = Object.keys(S.answers).length;
  $("prog").style.width = (n ? (100 * done / n) : 0) + "%";
  $("count").textContent = `${done} of ${n} graded`;
  if (done === n && n) return finish();
  const it = S.items[S.at], a = S.answers[it.i];
  const state = a ? `<span class="state ${LABEL[a][1]}">${LABEL[a][0]}</span>` : "";
  const steps = it.steps.length ? `<section><details><summary>Tool calls (${it.steps.length})</summary><ol>${
    it.steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ol></details></section>` : "";
  const ref = it.expected != null ? `<section class="ref"><h2>What a correct answer must do</h2><div class="text">${esc(it.expected)}</div></section>` : "";
  $("main").innerHTML = `
    <div class="meta">Item ${S.at + 1} of ${n} · case <b>${esc(it.case)}</b>${state}</div>
    <div class="grid">
      <div><section><h2>Task</h2><div class="text">${esc(it.input)}</div></section>${ref}${steps}</div>
      <div><section class="answer"><h2>Agent's answer</h2><div class="text">${esc(it.output)}</div></section>
        <section><h2><label for="note">Note (optional)</label></h2><textarea id="note" placeholder="Why, in a few words. Press N to type here."></textarea></section></div>
    </div>`;
}
function finish() {
  $("actions").style.display = "none";
  $("main").innerHTML = `<div class="done"><h1>All ${S.items.length} graded.</h1>
    <p>Your labels are saved. You can close this tab; the terminal shows what happens next.</p></div>`;
  fetch("/api/finish", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
}
async function grade(c) {
  const it = S.items[S.at];
  const note = ($("note") || {}).value || "";
  const r = await fetch("/api/label", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ i: it.i, choice: c, note }) });
  if (!r.ok) { $("count").textContent = "could not save: is the terminal still running?"; return; }
  S.answers[it.i] = c;
  const next = S.items.findIndex((x, k) => k > S.at && !S.answers[x.i]);
  const first = S.items.findIndex((x) => !S.answers[x.i]);
  S.at = next >= 0 ? next : (first >= 0 ? first : S.at);
  render();
}
function move(d) { S.at = Math.min(S.items.length - 1, Math.max(0, S.at + d)); render(); }
const keys = $("keys");
keys.checked = localStorage.getItem("cg-keys") !== "off";
keys.addEventListener("change", () => localStorage.setItem("cg-keys", keys.checked ? "on" : "off"));
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "TEXTAREA") { if (e.key === "Escape") e.target.blur(); return; }
  if (!keys.checked || e.target.tagName === "INPUT") return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "p" || e.key === "f" || e.key === "?") { e.preventDefault(); grade(e.key); }
  else if (e.key === "j") move(1); else if (e.key === "k") move(-1);
  else if (e.key === "n") { e.preventDefault(); ($("note") || {}).focus?.(); }
});
document.querySelectorAll("button.grade").forEach((b) => b.addEventListener("click", () => grade(b.dataset.c)));
$("prev").addEventListener("click", () => move(-1));
$("next").addEventListener("click", () => move(1));
fetch("/api/items").then((r) => r.json()).then((d) => {
  S.items = d.items; S.answers = d.answers || {};
  const first = S.items.findIndex((x) => !S.answers[x.i]); S.at = first >= 0 ? first : 0; render();
});
</script>
</body>
</html>
"""
