# Especificação Arquitetural: Framework Multi-AI de Desenvolvimento (`orch`)

**Versão:** 1.3.0
**Revisado em:** 2026-12-28
**Escopo-alvo:** Orquestração multi-provedor (Claude, Gemini, Codex/OpenAI, OpenRouter e gateways/CLIs customizados) com isolamento via Git Worktrees, compartilhamento de contexto via MCP/Blackboard, auditoria e histórico detalhado por modelo, segurança multicamadas e suporte multi-ambiente (máquinas locais, servidores Linux e nuvem).

> Esta especificação descreve a arquitetura-alvo e o estado real da implementação. O uso prático está documentado no [README](../README.md) e em [deploy/README.md](../deploy/README.md).

### Estado do código neste repositório

O código atual implementa todos os blocos da arquitetura: TUI (`orch`), modo headless (`orch run --headless`, sequencial ou `--parallel` em DAG com contratos especulativos automáticos), daemon anexável multi-sessão (`orch daemon` + `deploy/orch-daemon.service`), painel Web + REST API autenticados (`orch web`, SSE em `/api/events/stream`, mTLS opcional) e webhooks assinados (`deployment.webhook_url`), configuração declarativa por `agents.yaml` com aprovação criptográfica (`orch trust`), agente planejador (`triage_router`) + loop de revisão QA, pool pré-aquecido de worktrees (`orch prewarm`) com compartilhamento seguro de caches (`deployment.shared_cache_paths`), hook `prepare-commit-msg` por worktree e rebase seletivo (`/sync`), extração AST com Python `ast` + suporte opcional a `tree-sitter` (`orch-ai[ast]`), tracing OpenTelemetry opcional (`orch-ai[otel]` / `ORCH_OTEL_JSONL_PATH`), drivers híbridos para CLIs (com opção de sandbox em container `security.cli_container_image`) e APIs (com continuidade de sessão), Blackboard e histórico em SQLite ou PostgreSQL (`fail-closed` em produção, com `LISTEN/NOTIFY` no canal `orch_events`), retenção e filtros de histórico, Merge Gate (com `isolate_home` e `container_image` Docker), serviço remoto de coordenação (`orch coordination serve` com ACL SHA-256, JWT HS256 e mTLS `--ca-file`), manifestos endurecidos de Kubernetes (`deploy/k8s/`), suporte a monorepo e DAG multi-repositório via `orch workspace`. O servidor MCP local suporta `http` (com token Bearer por agente) e `stdio` (`orch mcp stdio`).

Limitações operacionais explícitas mantidas por segurança: o DAG multi-repositório sugerido por `orch workspace plan` continua revisável pelo operador antes da execução, e merges entre repositórios Git distintos não formam uma transação atômica (sendo reconciliados por `orch workspace recover`).

---

## 1. Visão Geral e Objetivos da Arquitetura-alvo

O **`orch`** busca ser um plano de controle (*control plane*) para desenvolvimento assistido por múltiplos modelos e provedores de Inteligência Artificial operando simultaneamente no mesmo repositório. A arquitetura-alvo trata estes cinco desafios:

1. **Concorrência sem Conflito:** Isolamento físico por agente via `git worktree` e travamento semântico (*locks/leases*) antes da edição de arquivos críticos.
2. **Rastreabilidade e Histórico Granular por Modelo:** Registro completo da linha do tempo de decisões, ferramentas acionadas, diffs, custo e autoria linha a linha (`git blame`) para cada modelo/provedor.
3. **Compartilhamento Assíncrono e Econômico:** Troca de contratos, schemas e status em tempo real via servidor **MCP (Model Context Protocol)** e estado centralizado (*Blackboard*) com envio apenas de *deltas*.
4. **Flexibilidade de Autenticação e Topologia:** Suporte híbrido tanto a **sessões autenticadas localmente** (assinaturas via CLIs oficiais) quanto a **chaves de API / OpenRouter**, executando em notebooks locais, servidores bare-metal ou clusters na nuvem.
5. **Simplicidade e Segurança:** Experiência unificada em um único terminal com isolamento de sistema de arquivos, mascaramento de segredos e *Merge Gate* automatizado.

---

## 2. Arquitetura Lógica do Sistema

O diagrama abaixo representa o desenho-alvo; componentes como Web, DAG de triagem, PostgreSQL e slots pré-aquecidos ainda não fazem parte da implementação.

```text
+-----------------------------------------------------------------------------------+
|                        INTERFACE DE CONTROLE (TUI / Web / Headless)               |
|   [Painel de Agentes]  [Feed Blackboard]  [Diff & Merge Gate]  [Timeline/History] |
+-----------------------------------------+-----------------------------------------+
                                          | (Eventos em Tempo Real / Zero-Polling)
+-----------------------------------------v-----------------------------------------+
|                           ORQUESTRADOR & TRIAGE ROUTER                            |
|  - Decomposição DAG      - Escalonamento em Cascata     - Hot-Swap de Modelos     |
|  - Extrator AST (tree-sitter)  - Secret Redactor        - Firewall de Shell       |
+-----------------+-----------------------+-----------------------+-----------------+
                  |                       |                       |
      +-----------v-----------+   +-------v-------+   +-----------v-----------+
      |   MCP SERVER CENTRAL  |   | LOCK MANAGER  |   |   WORKTREE POOL       |
      | (Blackboard / Delta)  |   | (Leases AST)  |   | (Slots Pré-Aquecidos) |
      +-----------+-----------+   +-------+-------+   +-----------+-----------+
                  |                       |                       |
                  +-----------------------+-----------------------+
                                          | (SQLite WAL / Postgres)
+-----------------------------------------v-----------------------------------------+
|                   EVENT LEDGER & MODEL HISTORY STORE (Auditoria)                  |
|  - Timeline por Modelo   - Causalidade (Inputs -> Tool Calls -> Commits) - FinOps |
+-----------------------------------------v-----------------------------------------+
|                         CAMADA DE DRIVERS HÍBRIDOS (AgentDriver)                  |
|                                                                                   |
|  [Claude Driver]        [Gemini Driver]        [Codex Driver]      [OpenRouter]   |
|  - CLI (`claude -p`)    - CLI (`gemini -p`)    - CLI (`codex exec`) - API SDK     |
|  - API (`anthropic`)    - API (`google-genai`) - API (`openai`)     - CLI Proxy   |
+--------+-----------------------+-----------------------+-------------------+------+
         |                       |                       |                   |
+--------v--------+     +--------v--------+     +--------v--------+ +--------v------+
| Worktree Slot 1 |     | Worktree Slot 2 |     | Worktree Slot 3 | | Worktree Slot 4|
| ai/claude-api   |     | ai/gemini-ui    |     | ai/codex-qa     | | ai/or-algo    |
+-----------------+     +-----------------+     +-----------------+ +---------------+
```

---

## 3. Os 5 Pilares Técnicos

### 3.1. Isolamento Físico com Pool de Git Worktrees
* **Implementado:** Cada agente usa `.orch/worktrees/<agent_id>` e a branch `ai/<agent_id>`. É possível pré-aquecer slots limpos via `orch prewarm` (com medição de latência por slot) e compartilhar caches declarados (`deployment.shared_cache_paths`, aprovados via `orch trust`) por symlinks seguros fora do `git add` e removidos com segurança no `orch clean --apply`.
* **Preservação de trabalho:** Uma branch não integrada ou um worktree com mudanças locais não é resetado para iniciar uma tarefa normal nem sobrescrito pelo `prewarm`. A continuação de trabalho pendente precisa ser explícita.

### 3.2. Rastreabilidade Nativa no Git
* **Implementado:** Os commits criados por `WorktreeManager.commit_agent_changes` recebem identidade Git do agente e trailers com agente, provedor, modelo solicitado/roteado e tarefa. Além disso, o provisionamento instala um hook `prepare-commit-msg` idempotente e isolado por worktree (`.orch/worktree-hooks/<agent_id>`, via `extensions.worktreeConfig` + `core.hooksPath`, sem alterar `.git/hooks`), garantindo os trailers também em commits manuais realizados por CLIs dentro do worktree.
* **Formato de trailers atual:**
  ```text
  Agent-ID: backend
  Model-Provider: claude
  Requested-Model: claude-sonnet-4-6
  Routed-Model: claude-sonnet-4-6
  Task-ID: T-1234
  ```

### 3.3. Compartilhamento Assíncrono (Blackboard + MCP)
* **Implementado:** O servidor HTTP local implementa o handshake MCP (`initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`) e expõe `acquire_lock`, `release_lock`, `publish_contract`, `get_delta_events`, `get_repo_map`, `safe_write_file` e `read_peer_artifact` (leitura isolada e redigida do worktree de outro agente). O estado do Blackboard fica em SQLite (local) ou PostgreSQL (quando configurado ou em modo `server`/`cloud`/`ORCH_ENV=production`) e os eventos podem ser consultados por ID incremental.
* **Coordenação local e remota:** Antes de uma tarefa ou limpeza, o `orch` adquire lease exclusivo de worktree e slot de capacidade. SQLite local coordena processos/clones na mesma máquina; para hosts diferentes, `orch coordination serve` coordena leases, eventos do Blackboard e estado/artefatos de workspace com revisão CAS, ACL por SHA-256, rate limit, cotas, `/readyz` e `/metrics`. O serviço só aceita HTTP em loopback (ou atrás de `--trusted-proxy`); acesso externo requer HTTPS.
* **Limites atuais:** O endpoint MCP local suporta `http` (loopback com token Bearer por agente revogado ao fim do turno e bloqueio de CSRF/DNS rebinding) e `stdio` (`orch mcp stdio --agent <id>`, sem porta de rede). A notificação em tempo real entre processos ainda usa polling (com `known_revision` no workspace) em vez de pub/sub distribuído.

### 3.4. Roteamento Inteligente e Economia de Tokens
* **Implementado:** `routing_policy.roles` escolhe agentes e modelos por papel; o planejador (`routing_policy.planner`, usando `triage_router`) decompõe o pedido em tarefas por agente, critérios de aceite verificados pelo QA e, com `--parallel` / `routing_policy.parallel: true`, um grafo acíclico (`depends_on`) + **contratos especulativos automáticos** (`routing_policy.speculative_contracts`, publicados no Blackboard e injetados em todos os agentes paralelos) para executar agentes independentes em paralelo com *fan-in* de branches; `orch workspace plan` gera DAGs revisáveis multi-repositório. O `RepoMapExtractor` constrói mapa compacto com AST Python (incluindo tipos e decoradores), `tree-sitter` opcional para TS/JS/Go/Rust/Java/C#/Ruby/PHP/Kotlin (`orch-ai[ast]`, com fallback regex), `.gitignore` e cache por arquivo. Falhas podem acionar `escalate_to`, retries no mesmo worktree, overflow de 429 para OpenRouter (opt-in) e `fallback_chain`; o teto `max_cost_usd` protege contra gastos excessivos.
* **Prefixo de prompt:** O prompt separa um prefixo fixo compartilhado entre agentes (com suporte a `cache_control` na API Anthropic) de objetivo/deltas/status do time.

### 3.5. Merge Gate e Sincronização Seletiva
* Nenhuma IA realiza o merge pela interface normal; o operador pode integrar uma branch `MERGE_READY` pela TUI ou comando `/merge` (ou via `--headless --merge`). Ao integrar com sucesso, o orquestrador publica o evento `sync_required` no Blackboard indicando a branch integrada e os agentes afetados.
* O Merge Gate executa `git diff --check` e os comandos em `merge_gate.commands`, como listas de argumentos sem shell, com timeout. As verificações rodam quando o agente termina e novamente no merge. Uma falha preserva branch e trabalho.
* **Sincronização seletiva pós-merge:** `WorktreeManager.sync_branch_with_base`, `OrchestratorEngine.sync_peer_worktrees` e o comando `/sync [agente]` na TUI executam `git rebase` seletivo de worktrees limpos sobre a branch de integração atualizada, abortando de forma limpa em caso de conflito e registrando `worktree_synced` / `worktree_sync_conflict` no Blackboard.

---

## 4. Histórico Granular e Auditoria por Modelo

O código mantém um ledger SQLite de eventos do Blackboard e uma tabela de histórico por execução de agente. As métricas dependem do que cada CLI/API reporta; CLI pode registrar custo zero, e o histórico não representa cada ferramenta ou decisão do modelo.

### 4.1. Campos atuais do histórico por turno

Cada registro inclui `session_id`, `task_id`, `agent_id`, papel, provedor, modo de autenticação, modelos solicitado e roteado, tipo de ação, resumo, arquivos alterados, estatística do diff, tokens de entrada/cache/saída, custo, latência e status. Eventos do Blackboard armazenam mensagens estruturadas separadamente. Não há atualmente grafo causal completo, hash/contagem de linhas por arquivo, nem ledger imutável.

### 4.2. Consulta na TUI e CLI

* A TUI mostra barra de sessão com custo total/planejador e orçamento (`max_cost_usd`), eventos atuais, diffs do worktree selecionado, cancelamento de turno ativo (`/cancel <agente>`) e consulta filtrada de histórico (`/history agent=... model=... file=... status=...`).
* `orch history` lista entradas recentes com filtros (`--agent`, `--provider`, `--model`, `--session`, `--status`, `--file`, `--limit`); `orch history --by-model` agrupa por provedor/modelo; `orch history --export md` e `--export json` exportam o histórico salvo (incluindo `parent_event_id` causal entre planejamento, turnos, retries e rodadas de QA).
* `history.enabled`, `history.track_diffs` e `history.retention_days` controlam respectivamente a gravação de novos turnos, a inclusão de `files_touched`/`diff_stat` e o expurgo automático de registros vencidos na inicialização.

---

## 5. Camada de Drivers Híbridos (API, Login CLI e OpenRouter)

Os drivers normalizam respostas em `DriverResult`. O código atual usa processos de CLI e requisições HTTP com `httpx`; não depende dos SDKs descritos na arquitetura original.

| Provedor | CLI atual | API atual |
| --- | --- | --- |
| **Claude** | `claude -p`, ferramentas de arquivo e modo restrito | Anthropic Messages API; também pode rotear via OpenRouter conforme autenticação |
| **Gemini** | `gemini -p`, `auto_edit`; sandbox Docker obrigatório por padrão, configurável | Google `generateContent` via HTTP |
| **Codex/OpenAI** | `codex exec`, `workspace-write`, não interativo, config do usuário ignorada | OpenAI Chat Completions via HTTP |
| **OpenRouter** | Não há CLI própria; o driver usa a API compatível com OpenAI | Chat Completions, ordenação do provedor e até três modelos da cadeia de fallback configurada |

Quando configurado, o driver escala uma execução malsucedida para `escalate_to`; erros de rate limit no caminho CLI podem transbordar para OpenRouter se houver chave. Isso não equivale a replanejamento automático da tarefa.

### Continuidade de Sessão
* CLIs Claude e Gemini recebem retomada de sessão nativa nos turnos de continuação/correção; chamadas de API direta mantêm memória compacta e redigida dos últimos turnos por agente quando `continue_session=True` (usada em diretivas `@<agente>` e tentativas de correção do Merge Gate). Codex permanece efêmero (`--ephemeral`).
* A TUI permite trocar modelo/provedor (`/model`, `/switch`) e fixar rota (`/pin-all`) para turnos subsequentes. A tarefa atual não é migrada em tempo real.

---

## 6. Configuração Declarativa (`agents.yaml`)

O esquema carregado atualmente usa `deployment`, `providers`, `routing_policy`, `security`, `history` e `merge_gate`. Este é um exemplo reduzido compatível com o código:

```yaml
deployment:
  mode: local
  worktree_pool_size: 4
  mcp_transport: http
  mcp_host: 127.0.0.1
  mcp_port: 8765
  db_path: .orch/state.db

providers:
  openrouter:
    auth: api_key
    base_url: https://openrouter.ai/api/v1
    routing: throughput
    models:
      fast: qwen/qwen-2.5-coder-32b-instruct
      balanced: deepseek/deepseek-v3.2
    fallback_chain:
      - google/gemini-2.5-flash

routing_policy:
  triage_router:
    provider: openrouter
    tier: fast
  overflow_to_openrouter: true
  roles:
    backend:
      provider: openrouter
      tier: balanced

security:
  require_merge_gate: true
  gemini_cli_sandbox: required

merge_gate:
  commands:
    - [python, -m, pytest, -q]
  timeout_seconds: 600
```

`triage_router` é usado pelo agente planejador em `orch run` (quando `planner` ou `auto_triage` está ativo) e em `orch workspace plan`. `deployment.mode` (`server`/`cloud`) aplica fail-closed contra SQLite exigindo PostgreSQL; `deployment.mcp_transport` aceita `http` (padrão) e `stdio`.

---

## 7. Segurança Multicamadas (*Defense-in-Depth*)

1. **Path-Jail nas ferramentas de API:** As ferramentas de leitura e escrita validam caminhos dentro do worktree e bloqueiam metadados Git/Orch e arquivos de credenciais. O modo API não recebe ferramenta de shell.
2. **Secret Redactor:** Conteúdo lido pelas ferramentas de API passa pelo redator antes de ser enviado ao provedor. Eventos e resumos do histórico também são redigidos. Isso não substitui um sandbox do sistema operacional.
3. **Permissões das CLIs:** Claude recebe ferramentas de arquivo e `--restricted` (Claude Code v2.1.248 ou posterior), que restringe ferramentas integradas ao diretório de trabalho, mas não é um sandbox do sistema operacional; Gemini usa `auto_edit` e sandbox Docker obrigatório por padrão; Codex usa `codex exec` não interativo com `workspace-write` e ignora config do usuário. `security.gemini_cli_sandbox` também aceita `auto` e `disabled`.
4. **Isolamento de Credenciais por Subprocesso:** Processos CLI e comandos do Merge Gate recebem ambiente reduzido. As ferramentas de API recebem apenas as chaves necessárias ao provedor chamado.
5. **Coordenação Remota:** O serviço de leases exige token de ao menos 32 caracteres, valida chaves de repositório e limita TTL a 30–3600 segundos. Hosts remotos devem usar HTTPS; binds fora de loopback sem TLS são recusados.
6. **MCP local endurecido:** O endpoint MCP local exige token de capacidade por agente (`Authorization: Bearer`, revogado ao fim do turno), valida `Host` de loopback e bloqueia requisições cross-origin (`Origin`). Permanece restrito a loopback por padrão.

---

## 8. Topologias de Implantação (Usuário, Servidor e Nuvem)

Somente a topologia local e o serviço separado de coordenação de leases estão implementados. As topologias de servidor e nuvem abaixo são metas arquiteturais, não um modo de implantação já suportado de ponta a ponta.

### 8.1. Máquina Local do Usuário (Desktop / Notebook)
* **Uso atual:** TUI ou execução headless em um processo por tarefa, com CLIs autenticadas localmente ou APIs configuradas.
* **Persistência:** Blackboard/histórico em SQLite no caminho `deployment.db_path` (padrão `.orch/state.db`); leases em SQLite do usuário. O serviço de coordenação HTTP opcional pode testar ou atender clientes de leases no mesmo host ou em hosts remotos via HTTPS.
* **MCP:** Servidor HTTP local, padrão `127.0.0.1:8765`; não tem autenticação própria.

### 8.2. Servidores Dedicados / VPS Linux (Alvo)
Um usuário pode executar `orch run --headless` por tarefa via SSH ou supervisor externo. Um daemon anexável, autenticação de serviço, sandbox por agente e gestão de credenciais integrada ainda não fazem parte do produto.

### 8.3. Nuvem / Arquitetura Distribuída (Alvo)
PostgreSQL/Redis, API/Webhooks, workers efêmeros em Kubernetes, mTLS/JWT e OpenTelemetry são propostas para evolução futura. O serviço HTTP implementado distribui somente leases; não é um control plane distribuído.

### Matriz Comparativa de Ambientes

| Componente | Máquina local (implementado) | Servidor Linux (implementado) | Nuvem/Kubernetes (implementado) |
| --- | --- | --- | --- |
| **Interface** | TUI, CLI headless, `orch web` (UI + REST API + SSE + webhooks) e `workspace web` | `orch daemon` (systemd/socket Unix), CLI via SSH, `orch web` com TLS/mTLS e `coordination serve` | Manifestos K8s (`deploy/k8s/`) + `coordination serve` com mTLS/JWT |
| **Banco** | SQLite (ou PostgreSQL opcional) | PostgreSQL obrigatório em produção (`ORCH_ENV=production`) + `LISTEN/NOTIFY` | PostgreSQL gerenciado + `LISTEN/NOTIFY` |
| **MCP** | HTTP local (token Bearer por agente) ou `stdio` | HTTP loopback ou `stdio` por subprocesso | `stdio` ou HTTP loopback dentro do pod |
| **Isolamento** | Git worktrees, PathJail, controles CLI, `security.cli_container_image` e `merge_gate.container_image` | `systemd` hardening + Docker containers (`cap-drop=ALL`) | `Job` efêmero non-root/read-only + `runtimeClassName` (gVisor/Kata) |

---

## 9. Fluxo Operacional Implementado

1. **Inicialização (`orch init`):** Cria `.orch/`, adiciona-a ao `.gitignore`, gera `agents.yaml` apenas quando não existe e lista sinais locais de CLIs/logins/chaves. Não testa conectividade com provedores.
2. **Submissão (`orch "<objetivo>"` ou `orch run --headless "<objetivo>"`):** O orquestrador monta um mapa de código compacto, publica o objetivo no Blackboard e agenda um turno para cada papel configurado. Não há decomposição dinâmica por triagem LLM.
3. **Execução:** Cada turno adquire lease, provisiona ou retoma worktree, recebe objetivo/deltas, chama o driver configurado e cria commit quando há alterações. Um turno por agente/worktree é permitido por vez.
4. **Supervisão:** A TUI mostra estado, tokens/custos reportados, eventos, histórico recente e diff. O operador pode enviar diretivas, trocar rotas, pausar/retomar e solicitar `/gate` ou `/merge` conforme estado do agente.
5. **Verificação e integração:** O Merge Gate executa `git diff --check` e os comandos configurados. O operador integra pela TUI, selecionando `MERGE_READY` e usando `Ctrl+M` ou o comando `/merge <agente>`. `orch history` lista/exporta registros; `orch clean` pré-visualiza a limpeza e `orch clean --apply` aplica somente a remoção segura.

## 10. Execução Declarativa Multi-repositório

`orch workspace run --manifest orch-workspace.yaml` valida os repositórios Git, papéis e grafo acíclico de tarefas. Cada tarefa usa o papel escolhido no `agents.yaml` do seu repositório e recebe worktree/branch únicos. Tarefas sem dependências pendentes podem executar em paralelo dentro do run, limitadas por `max_parallel` e pelo `deployment.worktree_pool_size` de cada projeto.

Uma tarefa pode declarar arquivos de saída em `artifacts`. Depois de passar pelo Merge Gate, esses arquivos são validados dentro do worktree, redigidos contra segredos e guardados no diretório do run. Tarefas dependentes recebem apenas os artefatos declarados pelas dependências diretas como contexto de referência. O relatório e o estado ficam em `.orch/workspace-runs/<run-id>/` relativo ao manifesto.

Para dependências dentro do mesmo repositório (incluindo pacotes de monorepo com `subdir`/`scope`), o worktree filho parte da primeira branch predecessora e integra (*fan-in*) eventuais branches predecessoras adicionais do mesmo repositório. Entre repositórios distintos, o código não é copiado; somente artefatos declarados são passados no contexto. A decomposição do objetivo pode ser gerada como rascunho por `orch workspace plan` e revisada no manifesto antes da execução.

`orch workspace merge --manifest orch-workspace.yaml --run-id <id> <task-id>...` respeita a ordem das dependências e repete o Merge Gate antes de cada integração. O hash do manifesto e os caminhos resolvidos dos repositórios são conferidos; mantenha o manifesto igual durante revisão e integração. A integração entre repositórios não é atômica; falhas parciais ficam registradas e as tarefas já integradas permanecem no respectivo repositório.
