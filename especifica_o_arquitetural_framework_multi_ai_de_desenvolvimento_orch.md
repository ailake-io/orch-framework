# Especificação Arquitetural: Framework Multi-AI de Desenvolvimento (`orch`)

**Versão:** 1.1.0  
**Escopo:** Orquestração multi-provedor (Claude, Gemini, Codex/OpenAI, OpenRouter) com isolamento via Git Worktrees, compartilhamento de contexto via MCP/Blackboard, auditoria e histórico completo por modelo, segurança multicamadas e suporte multi-ambiente (Máquinas de Usuário, Servidores Linux e Nuvem).

> Esta especificação descreve a arquitetura-alvo. O uso atualmente implementado e suas limitações estão documentados no README; não assuma que todos os componentes descritos aqui já existem.

---

## 1. Visão Geral e Objetivos

O **`orch`** é um plano de controle (*control plane*) para desenvolvimento assistido por múltiplos modelos e provedores de Inteligência Artificial operando simultaneamente no mesmo repositório. O sistema resolve os cinco principais gargalos da engenharia multi-agente:

1. **Concorrência sem Conflito:** Isolamento físico por agente via `git worktree` e travamento semântico (*locks/leases*) antes da edição de arquivos críticos.
2. **Rastreabilidade e Histórico Granular por Modelo:** Registro completo da linha do tempo de decisões, ferramentas acionadas, diffs, custo e autoria linha a linha (`git blame`) para cada modelo/provedor.
3. **Compartilhamento Assíncrono e Econômico:** Troca de contratos, schemas e status em tempo real via servidor **MCP (Model Context Protocol)** e estado centralizado (*Blackboard*) com envio apenas de *deltas*.
4. **Flexibilidade de Autenticação e Topologia:** Suporte híbrido tanto a **sessões autenticadas localmente** (assinaturas via CLIs oficiais) quanto a **chaves de API / OpenRouter**, executando em notebooks locais, servidores bare-metal ou clusters na nuvem.
5. **Simplicidade e Segurança:** Experiência unificada em um único terminal com isolamento de sistema de arquivos, mascaramento de segredos e *Merge Gate* automatizado.

---

## 2. Arquitetura Lógica do Sistema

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
* **Isolamento:** Nenhum agente opera na branch principal (`main`/`develop`). Cada worker recebe uma pasta isolada (`.orch/worktrees/slot-XX`) vinculada a uma branch dedicada (`ai/<agente>/<task-id>`).
* **Pool Pré-Aquecido:** Para eliminar latência de inicialização, o framework mantém um pool fixo de slots compartilhando caches de dependências (`node_modules`, `.venv`, caches `uv`/`pnpm`) via links simbólicos/hardlinks e reiniciando o estado entre tarefas com `git checkout -B` e `git reset --hard` (< 50 ms).

### 3.2. Rastreabilidade Nativa no Git
* **Identidade de Commit:** O orquestrador injeta variáveis exclusivas no ambiente de cada subprocesso:
  ```bash
  GIT_AUTHOR_NAME="Claude-Backend"
  GIT_AUTHOR_EMAIL="claude@orch.local"
  GIT_COMMITTER_NAME="Orch-Gatekeeper"
  GIT_COMMITTER_EMAIL="gatekeeper@orch.local"
  ```
* **Git Trailers Obrigatórios:** Um hook `commit-msg` gerenciado pelo framework anexa metadados estruturados a cada commit:
  ```text
  Agent-ID: backend-worker
  Model-Provider: openrouter
  Requested-Model: deepseek/deepseek-r1
  Routed-Model: deepseek/deepseek-r1
  Auth-Mode: api_key
  Task-ID: T-104
  ```

### 3.3. Compartilhamento Assíncrono (Blackboard + MCP)
* **Servidor MCP Unificado:** Expõe ferramentas padronizadas para todos os modelos, independentemente do provedor:
  * `acquire_lock(file_path, intent, ttl_seconds)`: Solicita exclusividade temporária sobre um arquivo ou símbolo antes de editar.
  * `release_lock(file_path)`: Libera o recurso após commit ou conclusão.
  * `publish_contract(topic, schema_or_summary)`: Publica interfaces (OpenAPI, tipos TypeScript, schemas Pydantic) para consumo imediato por outros agentes.
  * `fetch_delta_events(since_event_id)`: Retorna apenas as atualizações relevantes ocorridas desde o último turno daquele agente.
  * `read_peer_artifact(branch, file_path)`: Permite leitura segura (`git show branch:path`) de código produzido por outro agente sem tocar no próprio worktree.
* **Lease de Worktree:** Antes de uma tarefa ou limpeza, o `orch` adquire um lease exclusivo para o agente. O SQLite local coordena processos e clones que compartilham a mesma conta e máquina; para hosts diferentes, `orch coordination serve` oferece leases por HTTP autenticado, com banco persistente, renovação periódica e expiração automática. O serviço só aceita HTTP em loopback; acesso por outras máquinas requer HTTPS.

### 3.4. Roteamento Inteligente e Economia de Tokens
* **Triage Router:** Um modelo ultrarrápido classifica a demanda inicial, gera um grafo acíclico dirigido (DAG) e publica contratos iniciais (*speculative contracts*) para que Backend, Frontend e QA iniciem em paralelo no segundo zero.
* **Mapa AST (`tree-sitter`):** Extrai apenas assinaturas de funções, classes e exports (~85% menor que os arquivos brutos), reduzindo o consumo de janela de contexto.
* **Prefix Caching Estruturado:** Separa o prompt em bloco estático (regras + Repo Map + contratos congelados) e bloco dinâmico (diff recente + delta do Blackboard), maximizando acertos de cache nos provedores.
* **Escalonamento em Cascata (*Model Cascading*) e Transbordo:** Tarefas iniciam no tier configurado pelo usuário (`fast` ou `balanced`). Em caso de falha repetida nos testes ou erro `429` (limite de cota da assinatura CLI), o orquestrador escala automaticamente para um modelo superior ou chaveia para o fallback no **OpenRouter**.

### 3.5. Merge Gate e Sincronização Seletiva
* Nenhuma IA realiza merge direto na branch principal.
* Ao concluir uma subtarefa, a branch passa pelo **Merge Gate**: `git diff --check` e os comandos configurados pelo operador em `merge_gate.commands`. Os comandos são listas de argumentos, sem shell, executadas no worktree isolado com timeout. O merge roda as verificações novamente.
* Apenas quando um merge altera contratos compartilhados, o orquestrador emite um evento `sync_required` direcionado aos worktrees dependentes para executarem `git rebase` controlado.

---

## 4. Histórico Granular e Auditoria por Modelo

Para responder com precisão **"o que cada modelo fez, por que fez, quanto custou e qual impacto teve no código"**, o framework mantém um subsistema dedicado de histórico estruturado em duas camadas: **Ledger Transacional** (SQLite/PostgreSQL) e **Relatórios de Execução**.

### 4.1. O Que é Registrado por Modelo e Turno
Cada ação executada por um modelo gera um registro imutável vinculado ao `session_id`, `task_id`, `provider` e `model_name`:

| Dimensão Auditada | Dados Capturados | Finalidade Prática |
| :--- | :--- | :--- |
| **Identidade & Roteamento** | `agent_id`, `provider`, `requested_model`, `routed_model`, `auth_mode`, `escalation_level` | Saber se a tarefa foi resolvida pelo modelo primário ou se sofreu escalonamento/fallback. |
| **Grafo de Causalidade** | `trigger_event_id` (qual contrato/mensagem motivou a ação) e `emitted_event_ids` | Rastrear a cadeia de colaboração (ex.: contrato do Claude que disparou componente do Gemini). |
| **Ações & Ferramentas** | Arquivos lidos, locks adquiridos/negados, comandos de shell executados e status de saída | Entender o passo a passo operacional sem precisar ler logs brutos gigantescos. |
| **Mutações de Código** | `commit_hash`, arquivos criados/modificados/removidos, linhas `+`/`-` e *diffs* resumidos | Cruzar alterações exatas de código com o modelo responsável, mesmo antes do merge. |
| **Métricas & FinOps** | `input_tokens`, `cached_tokens`, `output_tokens`, `latency_ms`, `cost_usd` | Medir eficiência, economia obtida via cache/AST e custo real por funcionalidade. |

### 4.2. Schema do Histórico (`model_activity_log`)

```json
{
  "event_id": "evt_01J9X8K2M4",
  "timestamp": "2026-12-04T13:20:14Z",
  "session_id": "sess_checkout_v2",
  "task_id": "T-12",
  "agent": {
    "id": "backend-worker",
    "provider": "claude",
    "model": "claude-sonnet-4-6",
    "auth_mode": "cli_login"
  },
  "causality": {
    "triggered_by_event": "evt_01J9X8J9P0",
    "consumed_contracts": ["api.checkout.v1"]
  },
  "action": {
    "type": "file_mutation_and_commit",
    "summary": "Implementado endpoint POST /api/checkout com validação de estoque e idempotência",
    "files_touched": [
      { "path": "src/api/checkout.py", "added": 84, "removed": 6 },
      { "path": "src/schemas/order.py", "added": 32, "removed": 0 }
    ],
    "git_commit": "a4f91c2",
    "tests_passed": true
  },
  "metrics": {
    "input_tokens": 4120,
    "cached_tokens": 3400,
    "output_tokens": 980,
    "latency_ms": 4850,
    "cost_usd": 0.0
  }
}
```

### 4.3. Consulta na TUI, CLI e Exportação de Relatório
* **Aba `[H] History` na TUI:** Exibe uma linha do tempo filtrável por modelo (`@claude`, `@gemini`, `@codex`, `@openrouter`), por arquivo ou por `Task-ID`, permitindo inspecionar o raciocínio resumido e o diff de qualquer etapa passada.
* **Comandos de Auditoria no Terminal:**
  * `orch history --by-model`: Agrupa todo o trabalho da sessão por modelo (tarefas concluídas, arquivos alterados, taxa de sucesso nos testes e tokens/custo).
  * `orch history --file src/api/checkout.py`: Mostra a cronologia completa de quais modelos tocaram naquele arquivo e o que cada um alterou.
  * `orch export-changelog --format md`: Gera automaticamente um arquivo `AI_CHANGELOG.md` (ou descrição de Pull Request) listando o resumo técnico e os créditos de cada modelo participante.

---

## 5. Camada de Drivers Híbridos (API, Login CLI e OpenRouter)

O `AgentDriver` abstrai diferenças entre SDKs e binários de terminal, normalizando todas as saídas em um fluxo único de `AgentEvent` (`JSONL`).

| Provedor | Modo Assinatura (`cli_login`) | Modo API Direta (`api_key`) | Modo OpenRouter (`openrouter`) |
| :--- | :--- | :--- | :--- |
| **Claude** | `claude -p "{prompt}" --model {m} --output-format stream-json --permission-mode acceptEdits` | SDK `anthropic` (`messages.create`) | SDK `openai` (`base_url="https://openrouter.ai/api/v1"`) ou CLI com `ANTHROPIC_BASE_URL` |
| **Gemini** | `gemini -p "{prompt}" -m {m} --output-format stream-json` | SDK `google-genai` (`generate_content`) | Roteado via OpenRouter (`google/gemini-*`) |
| **Codex / OpenAI** | `codex exec "{prompt}" -m {m} --json --sandbox workspace-write --trust` | SDK `openai` (`responses.create`) | SDK `openai` (`base_url="https://openrouter.ai/api/v1"`) ou CLI com `OPENAI_BASE_URL` |
| **Modelos Abertos / Especializados** | — | — | `deepseek/deepseek-r1`, `qwen/qwen-2.5-coder-32b-instruct`, etc., com fallback nativo |

### Continuidade de Sessão
* **Drivers CLI:** Reutilizam flags nativas de retomada (`--continue` / resume session) no worktree isolado quando recebem instruções humanas via barra de comando (`@agente ...`).
* **Drivers API:** Mantêm o histórico compactado em memória/banco e reidratam o contexto com o `git diff` atual em caso de *hot-swap* de modelo (`/switch`).

---

## 6. Configuração Declarativa (`agents.yaml`)

O usuário define livremente seus modelos por provedor e por perfil de execução:

```yaml
runtime:
  mode: "local"                       # "local" | "server" | "cloud"
  state_backend: "sqlite"             # "sqlite" (WAL) | "postgres"
  mcp_transport: "stdio"              # "stdio" | "http_sse"
  worktree_slots: 4
  history_retention_days: 90
  auto_generate_pr_summary: true

providers:
  claude:
    auth: "cli_login"
    models:
      fast: "claude-haiku-4-5"
      balanced: "claude-sonnet-4-6"
      reasoning: "claude-opus-4-6"

  gemini:
    auth: "cli_login"
    models:
      fast: "gemini-2.5-flash-lite"
      balanced: "gemini-2.5-flash"
      long_context: "gemini-2.5-pro"

  codex:
    auth: "cli_login"
    models:
      fast: "gpt-5-mini"
      balanced: "gpt-5.2-codex"

  openrouter:
    auth: "api_key"                   # Lê OPENROUTER_API_KEY
    models:
      fast: "qwen/qwen-2.5-coder-32b-instruct"
      balanced: "deepseek/deepseek-v3.2"
      reasoning: "deepseek/deepseek-r1"
    fallback_chain:
      - "qwen/qwen-2.5-coder-32b-instruct"
      - "google/gemini-2.5-flash"

routing:
  triage:
    provider: "gemini"
    tier: "fast"
  roles:
    backend:
      provider: "claude"
      tier: "balanced"
      escalate_to: { provider: "claude", tier: "reasoning" }
    frontend:
      provider: "gemini"
      tier: "long_context"
    boilerplate:
      provider: "openrouter"
      tier: "fast"
    qa:
      provider: "codex"
      tier: "balanced"
```

---

## 7. Segurança Multicamadas (*Defense-in-Depth*)

1. **Path-Jail nas ferramentas de API:** As ferramentas de leitura e escrita validam caminhos dentro do worktree e bloqueiam metadados Git/Orch e arquivos de credenciais. O modo API não recebe ferramenta de shell.
2. **Secret Redactor:** Conteúdo lido pelas ferramentas de API passa pelo redator antes de ser enviado ao provedor. Eventos e resumos do Blackboard/histórico também passam pelo redator. Isso não substitui um sandbox do sistema operacional.
3. **Permissões das CLIs:** O Claude CLI recebe apenas ferramentas de arquivo, o Gemini CLI usa `auto_edit` com sandbox Docker obrigatório por padrão (`security.gemini_cli_sandbox: required`) e o Codex CLI usa `workspace-write` com aprovação `on-request`. Gemini pode usar `auto` para permitir fallback às confirmações nativas quando Docker não estiver disponível, ou `disabled` para desligar explicitamente o sandbox. Esses controles pertencem a cada CLI e variam com a versão/plataforma.
4. **Isolamento de Credenciais por Subprocesso:** Processos CLI e comandos do Merge Gate recebem uma lista reduzida de variáveis de ambiente; credenciais de API de outros provedores não são herdadas.
5. **Autenticação da Coordenação Remota:** O serviço de leases exige um token de pelo menos 32 caracteres, valida as chaves de repositório e limita a duração dos leases. Requisições de hosts remotos devem usar HTTPS; binds fora de loopback sem TLS são recusados.

---

## 8. Topologias de Implantação (Usuário, Servidor e Nuvem)

O framework separa o **Plano de Controle** (Orquestrador, Blackboard, Locks e History Store) dos **Workers de Execução**, permitindo rodar o mesmo projeto em três cenários distintos:

### 8.1. Máquina Local do Usuário (Desktop / Notebook)
* **Caso de uso:** Desenvolvimento interativo diário aproveitando assinaturas pessoais já logadas (`claude`, `gemini`, `codex`) combinadas com OpenRouter.
* **Arquitetura:** Processo único em Python rodando a **TUI (Textual)** no terminal principal. `orch run --headless` executa uma tarefa e encerra; não é um daemon.
* **Persistência & Transporte:** Blackboard/histórico em SQLite no estado local do projeto e leases em SQLite do usuário. A coordenação local de processos não precisa de servidor; `orch coordination serve` pode ser iniciado em `127.0.0.1` para testar o transporte HTTP autenticado entre clientes no mesmo host.
* **Sandbox:** Processos filhos isolados via `sandbox-exec` (macOS), `bubblewrap` / `bwrap` (Linux) ou restrição de diretório de trabalho (Windows/WSL2).
* **UX:** Comandos rápidos `orch init`, `orch "tarefa"` e `orch history`, com monitoramento em tempo real e aprovação manual do *Merge Gate*.

### 8.2. Servidores Dedicados / VPS Linux (Bare-Metal ou VM)
* **Caso de uso:** Execução contínua em máquinas remotas potentes (SSH), times compartilhando uma estação de build ou tarefas longas em background.
* **Arquitetura-alvo:** daemon (`systemd` ou `tmux`) expondo MCP autenticado e uma interface anexável. O servidor persistente, `orch attach` e painel Web são itens futuros; o comando headless atual é de tarefa única.
* **Autenticação:**
  * Preferência por chaves de API/OpenRouter via cofre de segredos ou variáveis de ambiente (`systemd EnvironmentFile`).
  * Para uso de contas CLI em servidor headless, realiza-se o login OAuth uma única vez via *device code* / encaminhamento de porta SSH, armazenando os tokens em diretório protegido por usuário UNIX (`chmod 700`).
* **Sandbox:** Isolamento por usuário de sistema dedicado (`orch-worker`) + namespaces Linux (`unshare` / `bubblewrap`) e cgroups para limitar CPU/RAM por agente.

### 8.3. Nuvem / Arquitetura Distribuída (Containers, Kubernetes e CI/CD)
* **Caso de uso:** Escala horizontal de dezenas de agentes paralelos, execução disparada por webhooks (Issues/PRs no GitHub/GitLab) e ambientes efêmeros sob demanda.
* **Arquitetura Desacoplada:**
  * **Control Plane Central:** Serviço stateless hospedando o Orquestrador, Triage Router, Lock Manager e Servidor MCP via **HTTP Streamable / SSE** autenticado por mTLS ou JWT.
  * **Persistência Distribuída:** Substituição do SQLite por **PostgreSQL** (para o Event Ledger, histórico consolidado por modelo, contratos do Blackboard e locks distribuídos com `pg_advisory_lock`) e **Redis** para pub/sub de eventos em tempo real entre pods.
  * **Workers Efêmeros (Sandboxes):** Cada agente sobe como um container isolado (Docker, Kubernetes Job, Firecracker MicroVM ou E2B) que clona o repositório (via *shallow clone* + cache de objetos Git em volume compartilhado), executa a tarefa e envia commits via `git push` para sua branch remota.
* **Observabilidade & FinOps:** Exportação nativa de métricas OpenTelemetry (latência por provedor, tokens economizados por cache, custo exato via OpenRouter) e geração automática de relatórios de auditoria por modelo nos Pull Requests.

### Matriz Comparativa de Ambientes

| Componente | Máquina do Usuário | Servidor Linux / VPS | Nuvem / Kubernetes |
| :--- | :--- | :--- | :--- |
| **Interface Principal** | TUI Interativa (`Textual`) | TUI via `orch attach` + CLI Headless | API / Web Dashboard / Webhooks Git |
| **Banco de Estado & Histórico** | SQLite (`PRAGMA journal_mode=WAL`) | SQLite WAL ou PostgreSQL local | PostgreSQL + Redis (Pub/Sub) |
| **Transporte MCP** | `stdio` ou `127.0.0.1` HTTP | HTTP/SSE local (Unix Socket / TCP) | HTTP Streamable / SSE com TLS + Auth |
| **Isolamento de Execução** | `git worktree` + `bwrap`/`sandbox-exec` | `git worktree` + Linux Namespaces/cgroups | Containers efêmeros / MicroVMs |
| **Autenticação Predominante** | Híbrida (`cli_login` + OpenRouter) | Híbrida (`EnvironmentFile` + OAuth persistido) | 100% API Keys / OpenRouter / Vault / KMS |

---

## 9. Fluxo Operacional de Ponta a Ponta

1. **Inicialização (`orch init`):** Detecta CLIs autenticados e chaves de API disponíveis, valida conectividade e cria o arquivo `agents.yaml` base.
2. **Submissão (`orch "<objetivo>"`):** O Triage Router analisa o *Repo Map* gerado via `tree-sitter`, cria o DAG de tarefas e publica os contratos iniciais no Blackboard.
3. **Execução Paralela:** Os workers assumem seus slots de `git worktree`, travam apenas os arquivos necessários via MCP (`acquire_lock`), implementam suas partes e publicam atualizações incrementais.
4. **Supervisão e Histórico Unificados:** O desenvolvedor acompanha progresso, custos, locks, diffs e a linha do tempo de cada modelo na mesma tela, podendo intervir (`@agente`), pausar ou trocar modelos ao vivo (`/switch`).
5. **Integração e Relatório:** O *Merge Gate* valida testes e lint, consolida as branches aprovadas na branch de integração, preserva a autoria no Git e exporta o histórico consolidado do que cada modelo executou.
