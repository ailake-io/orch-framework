# Especificação Arquitetural: Framework Multi-AI de Desenvolvimento (`orch`)

**Versão:** 1.2.0
**Revisado em:** 2026-12-05
**Escopo-alvo:** Orquestração multi-provedor (Claude, Gemini, Codex/OpenAI, OpenRouter) com isolamento via Git Worktrees, compartilhamento de contexto via MCP/Blackboard, auditoria e histórico detalhado por modelo, segurança multicamadas e suporte multi-ambiente (máquinas locais, servidores Linux e nuvem).

> Esta especificação descreve a arquitetura-alvo. O uso atualmente implementado e suas limitações estão documentados no README; não assuma que todos os componentes descritos aqui já existem.

### Estado do código neste repositório

O código atual oferece TUI e modo headless, configuração por `agents.yaml`, roteamento por papéis configurados, worktree por agente/tarefa, drivers para CLIs e APIs, Blackboard SQLite, histórico por turno, Merge Gate, coordenação de leases local/remota e execução declarativa de DAGs entre vários repositórios via `orch workspace`. O servidor MCP é local e não possui autenticação própria; por padrão escuta em loopback.

São itens de arquitetura-alvo, ainda não disponíveis como descritos abaixo: decomposição dinâmica por modelo em DAG, contratos especulativos automáticos, `tree-sitter`, sincronização seletiva após merge, backend PostgreSQL/Redis, painel Web, API/webhooks, OpenTelemetry e filtros de histórico por arquivo/modelo na CLI. O DAG multi-repositório é declarado pelo operador; o `orch` não inventa o plano nem sincroniza repositórios por um commit atômico. A coordenação remota implementada cobre leases de worktree, não distribui o orquestrador nem o Blackboard.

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
* **Implementado:** Cada agente usa `.orch/worktrees/<agent_id>` e a branch `ai/<agent_id>`, criada sob demanda. O código não compartilha caches de dependências entre worktrees.
* **Preservação de trabalho:** Uma branch não integrada ou um worktree com mudanças locais não é resetado para iniciar uma tarefa normal. A continuação de trabalho pendente precisa ser explícita.
* **Alvo futuro:** Pool pré-aquecido, compartilhamento seguro de caches e medição de latência de provisionamento.

### 3.2. Rastreabilidade Nativa no Git
* **Implementado:** Os commits criados por `WorktreeManager.commit_agent_changes` recebem identidade Git do agente e trailers com agente, provedor, modelo solicitado/roteado e tarefa. A autoria é aplicada pelo ambiente do subprocesso; commits manuais do agente não são interceptados por um hook global.
* **Formato de trailers atual:**
  ```text
  Agent-ID: backend
  Model-Provider: claude
  Requested-Model: claude-sonnet-4-6
  Routed-Model: claude-sonnet-4-6
  Task-ID: T-1234
  ```
* **Alvo futuro:** Um hook gerenciado que valide trailers em todos os commits feitos dentro do worktree.

### 3.3. Compartilhamento Assíncrono (Blackboard + MCP)
* **Implementado:** O servidor HTTP local expõe as ferramentas `acquire_lock`, `release_lock`, `publish_contract`, `get_delta_events`, `get_repo_map` e `safe_write_file`. O estado compartilhado do Blackboard fica em SQLite e os eventos podem ser consultados por ID incremental.
* **Lease de Worktree:** Antes de uma tarefa ou limpeza, o `orch` adquire um lease exclusivo para o agente. SQLite local coordena processos/clones na mesma máquina; para hosts diferentes, `orch coordination serve` oferece leases via HTTP autenticado, banco persistente, renovação periódica e expiração automática. O serviço só aceita HTTP em loopback; acesso por outras máquinas requer HTTPS.
* **Limites atuais:** O endpoint MCP, por padrão em `127.0.0.1`, não tem autenticação própria e não deve ser exposto à rede. O serviço remoto coordena leases; ele não replica eventos do Blackboard. `read_peer_artifact` e sincronização distribuída de Blackboard são propostas futuras.

### 3.4. Roteamento Inteligente e Economia de Tokens
* **Implementado:** `routing_policy.roles` escolhe agentes e modelos por papel. O orquestrador constrói um mapa compacto com o módulo AST padrão do Python e expressões regulares para outras linguagens. Uma falha pode acionar `escalate_to`; no caminho de autenticação CLI, um erro de rate limit pode transbordar para OpenRouter quando configurado, e o driver OpenRouter tenta a cadeia de fallback.
* **Prefixo de prompt:** O prompt separa regras/mapa de código de objetivo/deltas. Isso organiza o contexto, mas não garante cache nem uma porcentagem fixa de redução.
* **Alvo futuro:** Um modelo de triagem que crie DAG e contratos especulativos, `tree-sitter`, roteamento guiado por métricas e otimização de cache medida por provedor.

### 3.5. Merge Gate e Sincronização Seletiva
* Nenhuma IA realiza o merge pela interface normal; o operador pode integrar uma branch `MERGE_READY` pela TUI ou comando `/merge`.
* O Merge Gate executa `git diff --check` e os comandos em `merge_gate.commands`, como listas de argumentos sem shell, com timeout. As verificações rodam quando o agente termina e novamente no merge. Uma falha preserva branch e trabalho.
* **Alvo futuro:** Eventos `sync_required` e rebase seletivo automático dos worktrees dependentes; hoje não há esse fluxo.

---

## 4. Histórico Granular e Auditoria por Modelo

O código mantém um ledger SQLite de eventos do Blackboard e uma tabela de histórico por execução de agente. As métricas dependem do que cada CLI/API reporta; CLI pode registrar custo zero, e o histórico não representa cada ferramenta ou decisão do modelo.

### 4.1. Campos atuais do histórico por turno

Cada registro inclui `session_id`, `task_id`, `agent_id`, papel, provedor, modo de autenticação, modelos solicitado e roteado, tipo de ação, resumo, arquivos alterados, estatística do diff, tokens de entrada/cache/saída, custo, latência e status. Eventos do Blackboard armazenam mensagens estruturadas separadamente. Não há atualmente grafo causal completo, hash/contagem de linhas por arquivo, nem ledger imutável.

### 4.2. Consulta na TUI e CLI

* A TUI mostra eventos atuais, diffs do worktree selecionado e novas entradas do histórico durante a sessão; não oferece filtros por arquivo ou modelo.
* `orch history` lista entradas recentes; `orch history --by-model` agrupa por provedor/modelo; `orch history --export md` e `--export json` exportam o histórico salvo.
* `history.enabled`, `history.track_diffs` e `history.retention_days` existem no modelo de configuração, mas ainda não controlam gravação, coleta de diffs ou expurgo automático.

---

## 5. Camada de Drivers Híbridos (API, Login CLI e OpenRouter)

Os drivers normalizam respostas em `DriverResult`. O código atual usa processos de CLI e requisições HTTP com `httpx`; não depende dos SDKs descritos na arquitetura original.

| Provedor | CLI atual | API atual |
| --- | --- | --- |
| **Claude** | `claude -p`, ferramentas de arquivo e modo restrito | Anthropic Messages API; também pode rotear via OpenRouter conforme autenticação |
| **Gemini** | `gemini -p`, `auto_edit`; sandbox Docker obrigatório por padrão, configurável | Google `generateContent` via HTTP |
| **Codex/OpenAI** | `codex exec`, `workspace-write`, aprovação `on-request`, config do usuário ignorada | OpenAI Chat Completions via HTTP |
| **OpenRouter** | Não há CLI própria; o driver usa a API compatível com OpenAI | Chat Completions, ordenação do provedor e até três modelos da cadeia de fallback configurada |

Quando configurado, o driver escala uma execução malsucedida para `escalate_to`; erros de rate limit no caminho CLI podem transbordar para OpenRouter se houver chave. Isso não equivale a replanejamento automático da tarefa.

### Continuidade de Sessão
* A continuação depende das flags suportadas pelo driver/CLI; atualmente `--continue` é enviada ao Claude CLI. Gemini, Codex e chamadas de API não recebem o mesmo mecanismo de retomada.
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

`triage_router` identifica o provedor/modelo publicado no evento de despacho; a decomposição atual continua usando os papéis configurados, sem chamar um modelo de triagem. Campos como `deployment.mode`, `deployment.mcp_transport` e as opções `history.*` são aceitos pelo esquema, mas não alteram o runtime atual.

---

## 7. Segurança Multicamadas (*Defense-in-Depth*)

1. **Path-Jail nas ferramentas de API:** As ferramentas de leitura e escrita validam caminhos dentro do worktree e bloqueiam metadados Git/Orch e arquivos de credenciais. O modo API não recebe ferramenta de shell.
2. **Secret Redactor:** Conteúdo lido pelas ferramentas de API passa pelo redator antes de ser enviado ao provedor. Eventos e resumos do histórico também são redigidos. Isso não substitui um sandbox do sistema operacional.
3. **Permissões das CLIs:** Claude recebe ferramentas de arquivo e `--restricted` (Claude Code v2.1.248 ou posterior), que restringe ferramentas integradas ao diretório de trabalho, mas não é um sandbox do sistema operacional; Gemini usa `auto_edit` e sandbox Docker obrigatório por padrão; Codex usa `workspace-write`, aprovação `on-request` e ignora config do usuário. `security.gemini_cli_sandbox` também aceita `auto` e `disabled`.
4. **Isolamento de Credenciais por Subprocesso:** Processos CLI e comandos do Merge Gate recebem ambiente reduzido. As ferramentas de API recebem apenas as chaves necessárias ao provedor chamado.
5. **Coordenação Remota:** O serviço de leases exige token de ao menos 32 caracteres, valida chaves de repositório e limita TTL a 30–3600 segundos. Hosts remotos devem usar HTTPS; binds fora de loopback sem TLS são recusados.
6. **Limite do MCP atual:** O endpoint MCP local não autentica chamadas. O bind padrão é loopback; não configure host acessível publicamente sem adicionar uma camada de autenticação e transporte seguro.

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

| Componente | Máquina local (implementado) | Servidor Linux (alvo) | Nuvem/Kubernetes (alvo) |
| --- | --- | --- | --- |
| **Interface** | TUI e CLI headless | CLI/headless via SSH | API/Web/Webhooks (proposto) |
| **Banco** | SQLite | PostgreSQL opcional (proposto) | PostgreSQL + Redis (proposto) |
| **MCP** | HTTP local, sem autenticação própria | Transporte autenticado (proposto) | HTTP com TLS e auth (proposto) |
| **Isolamento** | Git worktrees e controles nativos por CLI | Namespaces/cgroups (proposto) | Containers/MicroVMs (proposto) |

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

Para dependências dentro do mesmo repositório, o worktree filho parte da branch predecessora e herda seus commits; cada tarefa pode ter no máximo uma dependência direta no mesmo repositório, permitindo formar uma cadeia. Entre repositórios, o código não é copiado; somente artefatos declarados são passados no contexto. A decomposição do objetivo em tarefas continua explícita no manifesto.

`orch workspace merge --manifest orch-workspace.yaml --run-id <id> <task-id>...` respeita a ordem das dependências e repete o Merge Gate antes de cada integração. O hash do manifesto e os caminhos resolvidos dos repositórios são conferidos; mantenha o manifesto igual durante revisão e integração. A integração entre repositórios não é atômica; falhas parciais ficam registradas e as tarefas já integradas permanecem no respectivo repositório.
