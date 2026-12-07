from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from orch.workspace import load_run_state


_PAGE = r'''<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Progresso do workspace | orch</title>
<style>
:root{font:16px/1.5 system-ui,sans-serif;color-scheme:light dark;--bg:#f4f6fa;--panel:#fff;--text:#172033;--muted:#65718a;--line:#dce2ec;--accent:#5269e8;--good:#14804a;--warn:#aa6500;--bad:#bd3444}
@media(prefers-color-scheme:dark){:root{--bg:#111522;--panel:#1b2131;--text:#edf1fb;--muted:#a2adc4;--line:#343d51;--accent:#94a3ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text)}main{max-width:1100px;margin:auto;padding:clamp(16px,4vw,40px)}header{display:flex;justify-content:space-between;align-items:flex-start;gap:20px;margin-bottom:24px}h1{font-size:clamp(1.5rem,4vw,2.2rem);line-height:1.15;margin:0 0 6px}.muted,.meta{color:var(--muted)}#updated{font-size:.9rem;white-space:nowrap}.panel,.task{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:20px;margin:14px 0;box-shadow:0 3px 14px #1111}.overview{display:grid;grid-template-columns:1fr auto;gap:12px;align-items:center}.status{font-size:1.2rem;font-weight:700}.stats{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}.stat{border:1px solid var(--line);border-radius:999px;padding:5px 11px;font-size:.9rem}.track{height:12px;border-radius:99px;background:var(--line);overflow:hidden;margin-top:16px}.fill{height:100%;width:0;background:var(--accent);transition:width .25s}.tasks{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:12px}.task{margin:0;padding:17px}.task h2{font-size:1.1rem;margin:0 0 5px;overflow-wrap:anywhere}.task p{margin:10px 0 0;white-space:pre-wrap;overflow-wrap:anywhere}.badge{display:inline-block;border-radius:999px;padding:3px 9px;background:var(--line);font-size:.82rem;font-weight:650}.badge.good{color:var(--good)}.badge.warn{color:var(--warn)}.badge.bad{color:var(--bad)}.error{border-left:3px solid var(--bad);padding-left:10px}.empty{padding:30px;text-align:center;color:var(--muted)}button{border:1px solid var(--line);border-radius:9px;background:var(--panel);color:var(--text);padding:8px 12px;font:inherit;cursor:pointer}button:focus-visible{outline:3px solid var(--accent);outline-offset:2px}@media(max-width:560px){header{display:block}#updated{display:block;margin-top:8px}.overview{grid-template-columns:1fr}.panel{padding:16px}}
</style>
</head>
<body><main>
<header><div><h1>Andamento do workspace</h1><div class="muted">Acompanhe as tarefas e os repositórios deste run.</div></div><div><button id="refresh" type="button">Atualizar agora</button><div id="updated" class="muted" aria-live="polite">Carregando…</div></div></header>
<section id="overview" class="panel" aria-live="polite"><div class="status">Carregando execução…</div></section>
<h2>Tarefas</h2><section id="tasks" class="tasks" aria-live="polite"><div class="empty">Buscando tarefas…</div></section>
<p class="muted">Painel somente para consulta. Atualiza automaticamente a cada 2,5 segundos. Para encerrar, volte ao terminal e pressione Ctrl+C.</p>
</main>
<script>
const overview=document.querySelector('#overview'), tasks=document.querySelector('#tasks'), updated=document.querySelector('#updated');
const escStatus=s=>({merge_ready:'Pronta para integrar',merged:'Integrada',running:'Em andamento',merging:'Integrando',pending:'Aguardando',blocked:'Bloqueada',error:'Falhou',merge_failed:'Falha ao integrar'}[s]||s||'Desconhecido');
function node(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e}
function render(data){overview.replaceChildren();const total=data.tasks.length,ready=data.tasks.filter(t=>['merge_ready','merged'].includes(t.status)).length,running=data.tasks.filter(t=>['running','merging'].includes(t.status)).length,failed=data.tasks.filter(t=>['error','blocked','merge_failed'].includes(t.status)).length,pct=total?Math.round(ready*100/total):0;
const wrap=node('div','overview'),info=node('div',''),title=node('div','status',`Run ${data.run_id} · ${escStatus(data.status)}`),stats=node('div','stats');info.append(title);for(const label of [`${ready}/${total} prontas`,`${running} em andamento`,`${failed} com falha`])stats.append(node('span','stat',label));info.append(stats);wrap.append(info,node('strong','',`${pct}%`));overview.append(wrap);const track=node('div','track'),fill=node('div','fill');fill.style.width=`${pct}%`;track.append(fill);overview.append(track);
tasks.replaceChildren();if(!total)tasks.append(node('div','empty','Este run ainda não tem tarefas.'));for(const task of data.tasks){const card=node('article','task'),heading=node('h2','',task.id),badge=node('span',`badge ${['merged','merge_ready'].includes(task.status)?'good':['error','blocked','merge_failed'].includes(task.status)?'bad':task.status==='running'?'warn':''}`,escStatus(task.status));card.append(heading,badge);card.append(node('div','meta',`${task.repository} · ${task.role}${task.branch?` · ${task.branch}`:''}`));card.append(node('div','meta',`Merge Gate: ${task.gate_passed?'passou':'pendente'}${task.attempts?` · ${task.attempts} tentativa(s)`:''}`));if(task.dependencies.length)card.append(node('div','meta',`Depende de: ${task.dependencies.join(', ')}`));if(task.summary)card.append(node('p','',task.summary));if(task.error)card.append(node('p','error',task.error));if(task.merge_error)card.append(node('p','error',task.merge_error));tasks.append(card)}updated.textContent=`Atualizado ${new Date().toLocaleTimeString()}`}
async function refresh(){try{const response=await fetch('/api/run',{cache:'no-store'});if(!response.ok)throw new Error(await response.text());render(await response.json())}catch(error){overview.replaceChildren(node('div','status','Não foi possível carregar o andamento.'),node('p','error',String(error)));updated.textContent='Tentando novamente…'}}
document.querySelector('#refresh').addEventListener('click',refresh);refresh();setInterval(refresh,2500);
</script></body></html>'''


class _LocalDashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _dashboard_payload(manifest_path: Path, run_id: str) -> dict[str, Any]:
    manifest, _run_dir, state = load_run_state(manifest_path, run_id)
    stored_tasks = state.get("tasks", {})
    tasks = []
    for task in manifest.tasks:
        item = stored_tasks.get(task.id, {})
        tasks.append(
            {
                "id": task.id,
                "repository": task.repository,
                "role": task.role,
                "dependencies": list(task.depends_on),
                "status": item.get("status", "pending"),
                "branch": item.get("branch"),
                "gate_passed": bool(item.get("gate_passed")),
                "summary": str(item.get("summary") or "")[:4000],
                "error": str(item.get("error") or "")[:4000],
                "merge_error": str(item.get("merge_error") or "")[:4000],
                "attempts": int(item.get("attempts") or 0),
            }
        )
    return {"run_id": run_id, "status": state.get("status", "unknown"), "tasks": tasks}


def serve_workspace_dashboard(
    manifest_path: Path,
    run_id: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8767,
    open_browser: bool = True,
) -> None:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("workspace web dashboard can only bind to localhost")
    if not 0 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    # Fail early on an invalid/missing run instead of opening a blank dashboard.
    load_run_state(manifest_path, run_id)
    address = "127.0.0.1" if host == "localhost" else host

    class Handler(BaseHTTPRequestHandler):
        server_version = "orch-workspace-dashboard"

        def _local_request(self) -> bool:
            peer = self.client_address[0].split("%", 1)[0]
            try:
                import ipaddress

                if not ipaddress.ip_address(peer).is_loopback:
                    return False
            except ValueError:
                return False
            host_header = self.headers.get("Host", "").lower()
            allowed = {"localhost", "127.0.0.1", "[::1]"}
            hostname = host_header.rsplit(":", 1)[0] if not host_header.startswith("[") else host_header.split("]", 1)[0] + "]"
            return hostname in allowed

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if not self._local_request():
                self._send(403, b"Local access only", "text/plain; charset=utf-8")
                return
            path = urlsplit(self.path).path
            if path == "/":
                self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/run":
                try:
                    payload = _dashboard_payload(manifest_path, run_id)
                except (OSError, ValueError, RuntimeError) as exc:
                    payload = {"error": f"{type(exc).__name__}: {exc}"}
                    self._send(503, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")
                    return
                self._send(200, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            else:
                self._send(404, b"Not found", "text/plain; charset=utf-8")

        def log_message(self, _format: str, *_args: Any) -> None:
            return

    server = _LocalDashboardServer((address, port), Handler)
    bound_host, bound_port = server.server_address[:2]
    browser_host = "[::1]" if ":" in str(bound_host) else "127.0.0.1"
    url = f"http://{browser_host}:{bound_port}/"
    print(f"Workspace dashboard: {url}")
    print("Somente leitura; pressione Ctrl+C para encerrar.")
    if open_browser:
        try:
            webbrowser.open(url)
        except webbrowser.Error:
            pass
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nPainel encerrado.")
    finally:
        server.shutdown()
        server.server_close()
