from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import ssl
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx

from orch import __version__
from orch.history import HistoryReporter
from orch.router import OrchestratorEngine
from orch.security import SecretRedactor
from orch.storage import PostgresBlackboardStore

logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _is_allowed_webhook_url(url: str) -> bool:
    parsed = urlsplit(url)
    if parsed.scheme == "https" and parsed.hostname:
        return True
    if parsed.scheme == "http" and parsed.hostname in _LOOPBACK_HOSTS:
        return True
    return False


def build_webhook_signature(secret: str, body: bytes) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


async def dispatch_webhook_event(
    *,
    webhook_url: str,
    secret_env: str = "ORCH_WEBHOOK_SECRET",
    event: dict[str, Any],
    timeout_seconds: float = 5.0,
) -> bool:
    """Deliver a redacted, optionally HMAC-SHA256-signed Blackboard event to a configured webhook."""
    if not _is_allowed_webhook_url(webhook_url):
        logger.warning("Refusing insecure non-HTTPS webhook URL: %s", webhook_url)
        return False
    raw = json.dumps(event, ensure_ascii=False, default=str)
    redacted, _ = SecretRedactor().redact(raw)
    body = redacted.encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": f"orch-webhook/{__version__}",
        "X-Orch-Event": str(event.get("event_type", "event")),
    }
    secret = os.getenv(secret_env, "").strip() if secret_env else ""
    if secret:
        headers["X-Orch-Signature"] = build_webhook_signature(secret, body)
    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.post(webhook_url, content=body, headers=headers)
            return 200 <= resp.status_code < 300
    except Exception:
        logger.warning("Webhook delivery failed for %s", webhook_url, exc_info=True)
        return False


_WEB_PAGE = r'''<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>orch Control Plane</title>
<style>
:root{font:15px/1.45 system-ui,sans-serif;color-scheme:light dark;--bg:#f4f6fa;--panel:#fff;--text:#172033;--muted:#65718a;--line:#dce2ec;--accent:#4a61e6;--good:#14804a;--warn:#aa6500;--bad:#bd3444}
@media(prefers-color-scheme:dark){:root{--bg:#101522;--panel:#192031;--text:#edf1fb;--muted:#9eaac2;--line:#313b50;--accent:#8fa0ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text)}main{max-width:1180px;margin:auto;padding:24px}
header{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:18px}
h1{margin:0;font-size:1.6rem}h2{margin:0 0 10px;font-size:1.1rem}
.muted{color:var(--muted)}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:12px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
input[type=text],textarea{width:100%;padding:9px 11px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--text);font:inherit}
button{border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--text);padding:7px 12px;font:inherit;cursor:pointer}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
button:disabled{opacity:.5;cursor:not-allowed}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;background:var(--line);font-size:.8rem;font-weight:600}
.badge.good{color:var(--good)}.badge.warn{color:var(--warn)}.badge.bad{color:var(--bad)}
pre,code{font-family:ui-monospace,SFMono-Regular,monospace;font-size:.86rem}
.log{max-height:240px;overflow:auto;font-family:ui-monospace,SFMono-Regular,monospace;font-size:.84rem;white-space:pre-wrap}
</style>
</head>
<body><main>
<header>
  <div><h1>orch Control Plane</h1><div id="session-meta" class="muted">Carregando sessão…</div></div>
  <div class="row"><button id="refresh-btn" type="button">Atualizar</button><span id="updated" class="muted"></span></div>
</header>

<section class="panel">
  <h2>Nova tarefa</h2>
  <form id="task-form">
    <textarea id="prompt" rows="2" placeholder="Descreva a tarefa de desenvolvimento…"></textarea>
    <div class="row" style="margin-top:8px">
      <input id="roles" type="text" placeholder="Papéis opcionais (ex: backend,qa)" style="max-width:280px">
      <label class="row"><input id="parallel" type="checkbox"> Paralelo (DAG)</label>
      <button id="dispatch-btn" class="primary" type="submit">Executar</button>
      <span id="dispatch-msg" class="muted"></span>
    </div>
  </form>
</section>

<section class="panel">
  <h2>Agentes</h2>
  <div id="agents" class="grid"></div>
</section>

<section id="diff-panel" class="panel" style="display:none">
  <div class="row" style="justify-content:space-between">
    <h2 id="diff-title">Branch Diff</h2>
    <button id="close-diff" type="button">Fechar</button>
  </div>
  <pre id="diff-content" class="log"></pre>
</section>

<div class="grid">
  <section class="panel">
    <h2>Blackboard (eventos recentes)</h2>
    <div id="events" class="log muted">Sem eventos ainda.</div>
  </section>
  <section class="panel">
    <h2>Histórico por modelo</h2>
    <div id="history" class="log muted">Sem registros ainda.</div>
  </section>
</div>
</main>
<script>
const TOKEN = __ORCH_TOKEN_JSON__;
const api = async (path, opts={}) => {
  const res = await fetch(path, {
    ...opts,
    cache: 'no-store',
    headers: {'Authorization': `Bearer ${TOKEN}`, 'Content-Type': 'application/json', ...(opts.headers||{})}
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
};
const clsFor = s => s==='MERGE_READY'||s==='MERGED'?'good':s==='ERROR'||s==='CANCELLED'?'bad':s==='WORKING'||s==='QUEUED'||s==='ESCALATING'?'warn':'';
const el = (tag, cls, text) => {const n=document.createElement(tag); if(cls)n.className=cls; if(text!==undefined)n.textContent=text; return n;};

async function act(agentId, action, body={}) {
  const msg = document.querySelector('#dispatch-msg');
  try {
    const res = await api(`/api/agents/${encodeURIComponent(agentId)}/${action}`, {method:'POST', body: JSON.stringify(body)});
    msg.textContent = `${agentId} ${action}: ${res.message || (res.ok ? 'ok' : 'falhou')}`;
    await refresh();
  } catch (e) { msg.textContent = `Erro em ${action}: ${e.message}`; }
}

async function showDiff(agentId) {
  const panel = document.querySelector('#diff-panel');
  const title = document.querySelector('#diff-title');
  const content = document.querySelector('#diff-content');
  try {
    const res = await api(`/api/agents/${encodeURIComponent(agentId)}/diff`);
    title.textContent = `Diff: ${agentId} (${res.branch})`;
    content.textContent = res.diff || '(sem diff)';
    panel.style.display = 'block';
  } catch (e) {
    title.textContent = `Diff: ${agentId}`;
    content.textContent = `Erro: ${e.message}`;
    panel.style.display = 'block';
  }
}

async function refresh() {
  try {
    const [st, ev, hi] = await Promise.all([api('/api/status'), api('/api/events?after_id=0'), api('/api/history?limit=25')]);
    const cap = st.max_cost_usd != null ? ` / $${st.max_cost_usd.toFixed(4)} cap` : '';
    document.querySelector('#session-meta').textContent =
      `Sessão ${st.session_id} · Custo $${st.total_cost_usd.toFixed(4)} (planner $${st.planner_cost_usd.toFixed(4)})${cap} · ${st.dispatch_running ? 'Executando…' : 'Pronto'}`;
    const agentsEl = document.querySelector('#agents');
    agentsEl.replaceChildren();
    for (const a of st.agents) {
      const card = el('div', 'panel');
      card.style.margin = '0';
      const head = el('div', 'row');
      head.append(el('strong', '', a.agent_id), el('span', `badge ${clsFor(a.status)}`, a.status));
      card.append(head);
      card.append(el('div', 'muted', `${a.role} · ${a.provider}/${a.model} · ${a.branch}`));
      card.append(el('div', 'muted', `Tokens: ${a.tokens_total} (cache ${a.cached_tokens}) · $${a.cost_usd.toFixed(4)}`));
      if (a.last_summary) card.append(el('div', '', a.last_summary));
      if (a.last_error) card.append(el('div', 'badge bad', a.last_error));
      const btns = el('div', 'row'); btns.style.marginTop = '8px';
      for (const [label, action, disabled] of [
        ['Diff', 'diff', false],
        ['Gate', 'gate', a.status === 'WORKING' || a.status === 'QUEUED'],
        ['Merge', 'merge', a.status !== 'MERGE_READY'],
        ['Sync', 'sync', a.status === 'IDLE' || a.status === 'WORKING'],
        ['Diretiva', 'directive', a.status === 'WORKING' || a.status === 'QUEUED'],
        ['Cancelar', 'cancel', a.status !== 'WORKING' && a.status !== 'QUEUED'],
      ]) {
        const b = el('button', '', label); b.type='button'; b.disabled = disabled;
        if (action === 'diff') {
          b.addEventListener('click', () => showDiff(a.agent_id));
        } else if (action === 'directive') {
          b.addEventListener('click', () => {
            const instruction = window.prompt(`Diretiva para @${a.agent_id}:`);
            if (instruction && instruction.trim()) act(a.agent_id, 'directive', {instruction: instruction.trim()});
          });
        } else {
          b.addEventListener('click', () => act(a.agent_id, action));
        }
        btns.append(b);
      }
      card.append(btns);
      agentsEl.append(card);
    }
    document.querySelector('#events').textContent = (ev.events || []).slice(-30).map(e =>
      `#${e.id} [${e.agent_id}] ${e.event_type}: ${JSON.stringify(e.payload || {})}`
    ).join('\n') || 'Sem eventos ainda.';
    document.querySelector('#history').textContent = (hi.records || []).map(r =>
      `#${r.event_id} [${r.agent_id}] ${r.provider}/${r.routed_model} (${r.status}) $${r.cost_usd.toFixed(4)} — ${r.summary}`
    ).join('\n') || 'Sem registros ainda.';
    document.querySelector('#updated').textContent = `Atualizado ${new Date().toLocaleTimeString()}`;
  } catch (e) {
    document.querySelector('#updated').textContent = `Erro: ${e.message}`;
  }
}

document.querySelector('#task-form').addEventListener('submit', async ev => {
  ev.preventDefault();
  const prompt = document.querySelector('#prompt').value.trim();
  if (!prompt) return;
  const rolesRaw = document.querySelector('#roles').value.trim();
  const roles = rolesRaw ? rolesRaw.split(',').map(s => s.trim()).filter(Boolean) : null;
  const parallel = document.querySelector('#parallel').checked;
  const msg = document.querySelector('#dispatch-msg');
  try {
    await api('/api/tasks', {method:'POST', body: JSON.stringify({prompt, roles, parallel})});
    msg.textContent = 'Tarefa iniciada.';
    document.querySelector('#prompt').value = '';
    await refresh();
  } catch (e) { msg.textContent = `Erro: ${e.message}`; }
});
document.querySelector('#close-diff').addEventListener('click', () => {
  document.querySelector('#diff-panel').style.display = 'none';
});
document.querySelector('#refresh-btn').addEventListener('click', refresh);
refresh();

// Live SSE push via authenticated fetch stream (falls back to periodic refresh on reconnect).
(async function connectStream() {
  let lastId = 0;
  while (true) {
    try {
      const res = await fetch(`/api/events/stream?after_id=${lastId}`, {
        cache: 'no-store',
        headers: {'Authorization': `Bearer ${TOKEN}`}
      });
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        buf += dec.decode(value, {stream: true});
        const frames = buf.split('\n\n');
        buf = frames.pop() || '';
        for (const frame of frames) {
          const idMatch = frame.match(/^id:\s*(\d+)/m);
          if (idMatch) lastId = Math.max(lastId, Number(idMatch[1]));
          if (/^event:/m.test(frame)) await refresh();
        }
      }
    } catch (_) {}
    await new Promise(r => setTimeout(r, 3000));
    await refresh();
  }
})();
setInterval(refresh, 10000);
</script>
</body></html>'''


class _ControlPlaneHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ControlPlaneWebServer:
    """Authenticated local/remote Web UI & REST API control plane for an OrchestratorEngine."""

    def __init__(
        self,
        engine: OrchestratorEngine,
        *,
        host: str = "127.0.0.1",
        port: int = 8768,
        token: str | None = None,
        certfile: str | None = None,
        keyfile: str | None = None,
        ca_file: str | None = None,
        trusted_proxy: bool = False,
    ) -> None:
        if not 0 <= port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        if ca_file and not (certfile and keyfile):
            raise ValueError("--ca-file requires --certfile and --keyfile to enable mTLS")
        is_loopback = host in _LOOPBACK_HOSTS
        if not is_loopback:
            if not token or len(token) < 32:
                raise ValueError("Non-loopback Web API requires a bearer token of at least 32 characters")
            if not ((certfile and keyfile) or trusted_proxy):
                raise ValueError("Non-loopback Web API requires --certfile/--keyfile or --trusted-proxy")
        self.engine = engine
        self.host = host
        self.port = port
        self.token = token or secrets.token_urlsafe(32)
        self.certfile = certfile
        self.keyfile = keyfile
        self.ca_file = ca_file
        self.trusted_proxy = trusted_proxy
        self._is_loopback = is_loopback
        self._loop = asyncio.new_event_loop()
        self._loop_thread: threading.Thread | None = None
        self._dispatch_lock = threading.Lock()
        self._dispatch_running = False
        self._last_dispatch_failures: list[str] = []
        self._server: _ControlPlaneHTTPServer | None = None
        self._server_thread: threading.Thread | None = None

    @property
    def scheme(self) -> str:
        return "https" if (self.certfile and self.keyfile) else "http"

    @property
    def url(self) -> str:
        display_host = "[::1]" if ":" in self.host else ("127.0.0.1" if self.host == "localhost" else self.host)
        return f"{self.scheme}://{display_host}:{self.port}"

    def _run_coro(self, coro: Any, timeout: float = 300.0) -> Any:
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    async def _subscribe_store(self) -> asyncio.Queue[dict[str, Any]]:
        return self.engine.store.subscribe()

    async def _unsubscribe_store(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self.engine.store.unsubscribe(q)

    @staticmethod
    async def _wait_store_event(q: asyncio.Queue[dict[str, Any]], timeout: float) -> dict[str, Any] | None:
        try:
            return await asyncio.wait_for(q.get(), timeout=timeout)
        except TimeoutError:
            return None

    def _start_dispatch(self, prompt: str, roles: list[str] | None, parallel: bool) -> bool:
        with self._dispatch_lock:
            if self._dispatch_running:
                return False
            self._dispatch_running = True
            self._last_dispatch_failures = []

        async def _runner() -> None:
            try:
                failures = await self.engine.dispatch_prompt(prompt, roles=roles, parallel=parallel)
                with self._dispatch_lock:
                    self._last_dispatch_failures = failures
            except Exception as exc:
                logger.exception("Web API task dispatch failed")
                with self._dispatch_lock:
                    self._last_dispatch_failures = [f"dispatch: {type(exc).__name__}: {exc}"]
            finally:
                with self._dispatch_lock:
                    self._dispatch_running = False

        asyncio.run_coroutine_threadsafe(_runner(), self._loop)
        return True

    def status_payload(self) -> dict[str, Any]:
        with self._dispatch_lock:
            running = self._dispatch_running
            last_failures = list(self._last_dispatch_failures)
        agents = [
            {
                "agent_id": n.agent_id,
                "role": n.role,
                "provider": n.provider,
                "model": n.model,
                "auth_mode": n.auth_mode,
                "branch": n.branch,
                "status": n.status,
                "tokens_total": n.tokens_total,
                "cached_tokens": n.cached_tokens,
                "cost_usd": n.cost_usd,
                "last_summary": n.last_summary,
                "last_error": n.last_error,
                "gate_failed": n.gate_failed,
            }
            for n in self.engine.agents.values()
        ]
        return {
            "session_id": self.engine.session_id,
            "version": __version__,
            "dispatch_running": running,
            "last_failures": last_failures,
            "final_branch": self.engine.final_branch,
            "planner_cost_usd": self.engine.planner_cost_usd,
            "total_cost_usd": self.engine.total_cost_usd(),
            "max_cost_usd": self.engine.config.routing_policy.max_cost_usd,
            "agents": agents,
            "active_locks": self.engine.store.list_active_locks(),
        }

    def start_background(self) -> None:
        self.engine.start_services()
        self._loop_thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._loop_thread.start()

        parent = self
        page_bytes = _WEB_PAGE.replace("__ORCH_TOKEN_JSON__", json.dumps(self.token)).encode("utf-8")
        bind_host = "127.0.0.1" if self.host == "localhost" else self.host

        class Handler(BaseHTTPRequestHandler):
            server_version = f"orch-web/{__version__}"

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                    "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
                )
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

            def _check_origin_and_host(self) -> bool:
                if parent._is_loopback:
                    peer = self.client_address[0].split("%", 1)[0]
                    try:
                        if not ipaddress.ip_address(peer).is_loopback:
                            return False
                    except ValueError:
                        return False
                    host_hdr = self.headers.get("Host", "").lower()
                    hostname = host_hdr.split("]", 1)[0] + "]" if host_hdr.startswith("[") else host_hdr.rsplit(":", 1)[0]
                    if hostname not in {"127.0.0.1", "localhost", "[::1]"}:
                        return False
                origin = self.headers.get("Origin")
                if origin:
                    parsed = urlsplit(origin)
                    host_hdr = self.headers.get("Host", "").lower()
                    if parsed.netloc.lower() != host_hdr:
                        return False
                return True

            def _is_authorized(self) -> bool:
                auth = self.headers.get("Authorization", "")
                scheme, _, token_val = auth.partition(" ")
                return scheme.lower() == "bearer" and bool(token_val) and hmac.compare_digest(token_val.strip(), parent.token)

            def _read_json(self) -> dict[str, Any] | None:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    return None
                if length < 0 or length > 262_144:
                    return None
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    return None
                return obj if isinstance(obj, dict) else None

            def do_GET(self) -> None:  # noqa: N802
                if not self._check_origin_and_host():
                    self._send_json(403, {"error": "Forbidden host or origin"})
                    return
                parsed = urlsplit(self.path)
                if parsed.path == "/":
                    self._send(200, page_bytes, "text/html; charset=utf-8")
                    return
                if parsed.path == "/api/health":
                    self._send_json(200, {"status": "ok", "version": __version__})
                    return
                if not self._is_authorized():
                    self._send_json(401, {"error": "Unauthorized"})
                    return
                if parsed.path == "/api/status":
                    self._send_json(200, parent.status_payload())
                    return
                if parsed.path == "/api/events":
                    qs = parse_qs(parsed.query)
                    try:
                        after_id = max(0, int((qs.get("after_id") or ["0"])[0]))
                    except ValueError:
                        self._send_json(400, {"error": "after_id must be an integer"})
                        return
                    events = parent.engine.blackboard.get_delta_events(after_id)
                    self._send_json(200, {"events": events})
                    return
                if parsed.path == "/api/events/stream":
                    qs = parse_qs(parsed.query)
                    try:
                        after_id = max(0, int((qs.get("after_id") or ["0"])[0]))
                        max_events_raw = (qs.get("max_events") or [""])[0]
                        max_events = max(1, min(1000, int(max_events_raw))) if max_events_raw else None
                    except ValueError:
                        self._send_json(400, {"error": "after_id/max_events must be integers"})
                        return
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    last_id = after_id
                    sent = 0
                    # Event-driven push: subscribe on the engine loop so new events wake SSE immediately.
                    sub_q = parent._run_coro(parent._subscribe_store())
                    try:
                        while True:
                            batch = parent.engine.blackboard.get_delta_events(last_id)
                            if batch:
                                for ev in batch:
                                    last_id = max(last_id, int(ev.get("id", last_id)))
                                    ev_type = str(ev.get("event_type", "event")).replace("\n", "")
                                    chunk = (
                                        f"id: {ev.get('id', 0)}\n"
                                        f"event: {ev_type}\n"
                                        f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                                    ).encode()
                                    self.wfile.write(chunk)
                                    self.wfile.flush()
                                    sent += 1
                                    if max_events is not None and sent >= max_events:
                                        return
                            else:
                                if max_events is not None and sent >= max_events:
                                    return
                                live_ev = parent._run_coro(parent._wait_store_event(sub_q, timeout=15.0))
                                if live_ev is None:
                                    self.wfile.write(b": keepalive\n\n")
                                    self.wfile.flush()
                                elif live_ev.get("event_type") == "agent_stream":
                                    chunk = (
                                        f"event: agent_stream\n"
                                        f"data: {json.dumps(live_ev, ensure_ascii=False)}\n\n"
                                    ).encode()
                                    self.wfile.write(chunk)
                                    self.wfile.flush()
                                    sent += 1
                                    if max_events is not None and sent >= max_events:
                                        return
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    finally:
                        try:
                            parent._run_coro(parent._unsubscribe_store(sub_q))
                        except Exception:
                            pass
                    return
                parts = [p for p in parsed.path.split("/") if p]
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "agents" and parts[3] == "diff":
                    agent_id = parts[2]
                    node = parent.engine.agents.get(agent_id)
                    if node is None:
                        self._send_json(404, {"error": f"Unknown agent '{agent_id}'"})
                        return
                    diff_text = parent._run_coro(parent.engine.wt_manager.get_branch_diff(node.branch))
                    redacted_diff, _ = parent.engine.store.redactor.redact(diff_text)
                    self._send_json(200, {"agent_id": agent_id, "branch": node.branch, "diff": redacted_diff})
                    return
                if parsed.path == "/api/history":
                    qs = parse_qs(parsed.query)
                    def _arg(name: str) -> str | None:
                        vals = qs.get(name)
                        return vals[0] if vals and vals[0] else None
                    try:
                        limit = max(1, min(500, int((qs.get("limit") or ["50"])[0])))
                    except ValueError:
                        self._send_json(400, {"error": "limit must be an integer"})
                        return
                    ns = (
                        parent.engine.coordination_namespace
                        if isinstance(parent.engine.store, PostgresBlackboardStore)
                        else None
                    )
                    filters = {
                        "agent_id": _arg("agent"),
                        "provider": _arg("provider"),
                        "model": _arg("model"),
                        "session_id": _arg("session"),
                        "status": _arg("status"),
                        "file_path": _arg("file"),
                    }
                    if _arg("by_model") in {"1", "true", "yes"}:
                        summary = HistoryReporter(parent.engine.store, namespace=ns).summarize_by_model(
                            limit=limit, **filters
                        )
                        self._send_json(200, {"by_model": summary})
                    else:
                        rows = parent.engine.store.query_history(limit=limit, namespace=ns, **filters)
                        self._send_json(200, {"records": rows})
                    return
                self._send_json(404, {"error": "Not found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_origin_and_host():
                    self._send_json(403, {"error": "Forbidden host or origin"})
                    return
                if not self._is_authorized():
                    self._send_json(401, {"error": "Unauthorized"})
                    return
                parsed = urlsplit(self.path)
                if parsed.path == "/api/tasks":
                    body = self._read_json()
                    if body is None:
                        self._send_json(400, {"error": "Malformed JSON body"})
                        return
                    prompt = body.get("prompt")
                    if not isinstance(prompt, str) or not prompt.strip():
                        self._send_json(400, {"error": "prompt must be a non-empty string"})
                        return
                    roles = body.get("roles")
                    if roles is not None and (not isinstance(roles, list) or not all(isinstance(r, str) for r in roles)):
                        self._send_json(400, {"error": "roles must be a list of strings"})
                        return
                    if roles:
                        unknown = sorted(set(roles) - set(parent.engine.agents))
                        if unknown:
                            self._send_json(400, {"error": f"unknown agent(s): {', '.join(unknown)}"})
                            return
                    parallel = bool(body.get("parallel", parent.engine.config.routing_policy.parallel))
                    if not parent._start_dispatch(prompt.strip(), roles, parallel):
                        self._send_json(409, {"error": "A task dispatch is already running"})
                        return
                    self._send_json(202, {"ok": True, "session_id": parent.engine.session_id, "parallel": parallel})
                    return

                parts = [p for p in parsed.path.split("/") if p]
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "agents":
                    agent_id, action = parts[2], parts[3]
                    if agent_id not in parent.engine.agents:
                        self._send_json(404, {"error": f"Unknown agent '{agent_id}'"})
                        return
                    if action == "cancel":
                        cancelled = parent.engine.cancel_agent(agent_id)
                        self._send_json(200, {"ok": cancelled, "message": "Cancellation requested" if cancelled else "Agent is not active"})
                        return
                    if action == "gate":
                        ok, message = parent._run_coro(parent.engine.run_agent_gate(agent_id))
                        self._send_json(200 if ok else 409, {"ok": ok, "message": message})
                        return
                    if action == "directive":
                        body = self._read_json()
                        instruction = body.get("instruction") if body else None
                        if not isinstance(instruction, str) or not instruction.strip():
                            self._send_json(400, {"error": "instruction must be a non-empty string"})
                            return
                        node = parent.engine.agents[agent_id]
                        asyncio.run_coroutine_threadsafe(
                            parent.engine.run_agent_turn(
                                node, extra_instruction=instruction.strip(), continue_session=True
                            ),
                            parent._loop,
                        )
                        self._send_json(202, {"ok": True, "message": f"Directive dispatched to @{agent_id}"})
                        return
                    if action == "merge":
                        ok, message = parent._run_coro(parent.engine.merge_agent_branch(agent_id))
                        self._send_json(200 if ok else 409, {"ok": ok, "message": message})
                        return
                    if action == "sync":
                        res = parent._run_coro(parent.engine.sync_peer_worktrees(agent_ids=[agent_id]))
                        ok, message = res.get(agent_id, (False, "Agent not synced"))
                        self._send_json(200 if ok else 409, {"ok": ok, "message": message})
                        return
                self._send_json(404, {"error": "Not found"})

        self._server = _ControlPlaneHTTPServer((bind_host, self.port), Handler)
        self.port = int(self._server.server_address[1])
        if self.certfile and self.keyfile:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=self.certfile, keyfile=self.keyfile)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            if self.ca_file:
                ctx.load_verify_locations(cafile=self.ca_file)
                ctx.verify_mode = ssl.CERT_REQUIRED
            self._server.socket = ctx.wrap_socket(self._server.socket, server_side=True)
        self._server_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._server_thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=5)
            self._loop_thread = None
        if not self._loop.is_closed():
            self._loop.close()
        self.engine.stop_services()


def serve_web_control_plane(
    repo_root: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8768,
    token: str | None = None,
    certfile: str | None = None,
    keyfile: str | None = None,
    ca_file: str | None = None,
    trusted_proxy: bool = False,
    open_browser: bool = True,
) -> None:
    from orch.config import load_config

    cfg = load_config(repo_root)
    engine = OrchestratorEngine(repo_root=repo_root, config=cfg)
    effective_token = token or os.getenv("ORCH_WEB_TOKEN", "").strip() or None
    server = ControlPlaneWebServer(
        engine,
        host=host,
        port=port,
        token=effective_token,
        certfile=certfile,
        keyfile=keyfile,
        ca_file=ca_file,
        trusted_proxy=trusted_proxy,
    )
    server.start_background()
    print(f"orch Control Plane Web UI: {server.url}/")
    print(f"API Bearer token: {server.token}")
    print("Pressione Ctrl+C para encerrar.")
    if open_browser and host in _LOOPBACK_HOSTS:
        try:
            webbrowser.open(f"{server.url}/")
        except webbrowser.Error:
            pass
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print("\nControl plane encerrado.")
    finally:
        server.stop()
