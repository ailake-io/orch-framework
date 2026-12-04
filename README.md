# orch — Multi-Provider AI Development Orchestrator

Framework em Python para orquestrar **Claude**, **Gemini**, **Codex/OpenAI** e **OpenRouter** em paralelo no mesmo repositório com:

- **Isolamento físico via Git Worktrees** (`.orch/worktrees/<agente>`) e autoria nativa por modelo (`GIT_AUTHOR_*` + Git Trailers).
- **Drivers híbridos**: reutiliza assinaturas locais via CLI headless (`claude -p`, `gemini -p`, `codex exec`) ou chaves de API (`OPENROUTER_API_KEY`, SDKs diretos) com transbordo automático em caso de *rate limit*.
- **Blackboard compartilhado via MCP** + **SQLite WAL** com locks por arquivo e cursor delta (`last_seen_event_id`).
- **Histórico granular por modelo** (`orch history --by-model` e `orch history --export md`).
- **TUI unificada em Textual** para acompanhar agentes, contratos, diffs e histórico em um único terminal.

## Instalação Rápida

```bash
pip install -e ".[all]"
orch init
orch "Implementar API de pagamentos e tela de checkout"
```
