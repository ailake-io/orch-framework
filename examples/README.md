# Exemplos executáveis

Estes exemplos mostram as APIs principais do `orch` usando dados fictícios e bancos temporários. Eles não chamam provedores de IA e não alteram o repositório. Execute-os a partir da raiz do projeto depois de instalar as dependências:

```bash
python -m pip install -e ".[dev]"
python examples/01_config.py
```

## Exemplos de Python

| Arquivo | O que demonstra | Funções e classes principais |
| --- | --- | --- |
| [`01_config.py`](01_config.py) | Lê a configuração ativa, detecta disponibilidade sem mostrar segredos e altera rotas apenas na memória do exemplo. | `load_config`, `detect_environment`, `OrchConfig.resolve_provider`, `resolve_model`, `hot_swap_role`, `pin_all`. |
| [`02_blackboard_history.py`](02_blackboard_history.py) | Publica evento, consulta deltas, adquire/renova/libera lease de arquivo e cria relatórios de histórico. | `BlackboardStore.publish_event`, `get_delta_events`, `acquire_lock`, `renew_lock`, `release_lock`, `list_active_locks`, `record_history`, `HistoryReporter.summarize_by_model`, `export_changelog`. |
| [`03_workspace_security.py`](03_workspace_security.py) | Lista, lê e grava arquivos em um workspace temporário; demonstra bloqueio de traversal, credenciais e comandos negados. | `AgentWorkspace.invoke`, `PathJail.resolve_safe`, `SecretRedactor.redact`, `ShellFirewall.validate`. |
| [`04_mcp_repo_map.py`](04_mcp_repo_map.py) | Publica um contrato no Blackboard por uma ferramenta MCP, consulta eventos, cria mapa de assinaturas e resume saída de comandos. | `SharedMCPServer.dispatch_tool`, `RepoMapExtractor.extract_python_signatures`, `build_repo_map`, `truncate_terminal_output`. |
| [`05_coordination_leases.py`](05_coordination_leases.py) | Mostra exclusividade, renovação e liberação de leases. Por padrão usa SQLite temporário; com `ORCH_COORDINATION_URL` usa o serviço configurado. | `LocalLeaseCoordinator`, `lease_coordinator`, métodos `acquire`, `renew`, `release`. |
| [`06_worktree_lifecycle.py`](06_worktree_lifecycle.py) | Cria um repositório Git temporário, provisiona um worktree, grava um commit de agente, roda o Merge Gate, integra e limpa a branch. | `WorktreeManager.provision_slot`, `commit_agent_changes`, `get_branch_diff`, `run_quality_checks`, `merge_branch`, `cleanup_worktrees`. |

Rode todos os exemplos com:

```bash
for example in examples/0*.py; do python "$example"; done
```

Os exemplos criam dados temporários. O exemplo 01 lê a configuração atual e informa apenas a presença de logins/chaves, nunca os valores. O exemplo 05 usa um banco descartável quando `ORCH_COORDINATION_URL` não está definido; quando ela está definida, adquire e libera leases no serviço configurado. Para direcioná-lo ao serviço HTTP local ou remoto, carregue primeiro o arquivo de ambiente usado pelo servidor:

```bash
set -a
source "$HOME/.config/orch-framework/coordination.env"
set +a
python examples/05_coordination_leases.py
```

## Funções e fluxo de uso

### Configuração

- `detect_environment()` informa se as CLIs estão instaladas, se há indícios de login e se variáveis de chave estão presentes. Não retorna os valores das chaves.
- `load_config(repo_root)` lê `agents.yaml` do projeto e a configuração global `~/.orch/config.yaml`, validando os dados em modelos Pydantic.
- `resolve_provider(requested_provider)` aplica um provedor fixado, se houver. `resolve_model(provider, tier, override)` escolhe o modelo pela configuração, tier ou override.
- `hot_swap_role(role, provider, model)` altera a rota de uma função dentro do objeto de configuração atual. `pin_all(provider, model)` fixa o provedor e modelo para esse objeto.

### Blackboard e histórico

- `publish_event(...)` grava um evento compartilhado e devolve seu ID. `get_delta_events(last_seen_id, exclude_agent)` recupera eventos mais recentes, opcionalmente sem eventos do próprio agente.
- `acquire_lock(path, owner, intent, ttl_seconds)` tenta obter um lease temporário e devolve `(adquirido, mensagem)`. `renew_lock(...)` renova lease ainda válido; `release_lock(...)` libera o lease do dono correspondente; `list_active_locks()` lista leases não expirados.
- `subscribe()` devolve uma `asyncio.Queue` para receber os próximos eventos em tempo real. `unsubscribe(queue)` remove a inscrição quando o consumidor terminar.
- `record_history(HistoryRecord(...))` grava uma entrada de auditoria. `query_history(limit)` consulta as entradas mais recentes. `HistoryReporter.summarize_by_model()` agrega tokens/custos por modelo e `export_changelog("md" | "json")` gera uma exportação.

### Workspace e segurança

- `AgentWorkspace.invoke("list_files", {})` lista arquivos permitidos; `invoke("search_code", {"query": ...})` busca texto/regex; `invoke("read_file", {"path": ...})` lê texto; `invoke("git_diff", {})` mostra status e diff; `invoke("edit_file", ...)` faz edição pontual; `invoke("write_file", {"path": ..., "content": ...})` grava e `invoke("delete_file", {"path": ...})` remove dentro do workspace. O wrapper retorna um dicionário com `ok` e dados ou erro.
- `PathJail.resolve_safe(path)` resolve um caminho e rejeita saídas do workspace, metadados internos e nomes de credenciais.
- `SecretRedactor.redact(text)` retorna `(texto_limpo, quantidade_substituída)`.
- `ShellFirewall.validate(command)` retorna normalmente se a string passar pela lista de bloqueio; levanta `SecurityViolationError` (subclasse de `PermissionError`) se encontrar um padrão proibido. Ele valida; não executa o comando.

### MCP, mapa de código e saída

- `SharedMCPServer.dispatch_tool(agent_id, tool_name, args)` despacha diretamente uma das ferramentas locais: `acquire_lock`, `release_lock`, `publish_contract`, `get_delta_events`, `get_repo_map` ou `safe_write_file`. A escrita segura exige que exista um worktree válido do agente em `.orch/worktrees/<agent_id>`.
- `SharedMCPServer.start_background()` inicia o endpoint HTTP local; `url` informa a URL base `/mcp` e `agent_token(agent_id)` / `agent_url(agent_id)` fornecem o token secreto por agente (enviado via `Authorization: Bearer <token>` ou `/mcp/<token>`, obrigatório junto com `Content-Type: application/json`, e revogado por `revoke_agent_token(agent_id)`); `stop()` encerra o servidor. Em uso normal, `OrchestratorEngine.start_services()` e `stop_services()` cuidam desse ciclo.
- `RepoMapExtractor.extract_python_signatures(source)` extrai assinaturas de classes/funções Python. `build_repo_map(root, max_files)` faz isso para arquivos suportados do repositório e ignora diretórios de build, ambientes virtuais e metadados.
- `truncate_terminal_output(stdout, stderr, exit_code)` mantém um resumo curto em sucesso e preserva contexto de erro em falhas.

### Worktrees e Merge Gate

`WorktreeManager` é usado pelo orquestrador para gerenciar branches de agentes. O exemplo 06 executa o ciclo isolado em um repositório temporário:

- `provision_slot(...)` cria ou retoma `.orch/worktrees/<agent_id>` e instala arquivos MCP/runtime do agente.
- `commit_agent_changes(...)` cria um commit com autoria e trailers de auditoria do agente.
- `get_branch_diff(branch)` retorna o diff em relação à branch de integração.
- `run_quality_checks(branch)` verifica branch, estado limpo, `git diff --check` e os comandos definidos no Merge Gate.
- `merge_branch(branch)` roda o Merge Gate outra vez e integra a branch na branch base.
- `cleanup_worktrees(apply=True)` remove apenas worktrees limpos e já integrados, sem lease ativo. Use `apply=False` para apenas pré-visualizar.

### Execução de tarefas

- `OrchestratorEngine.dispatch_prompt(prompt)` prepara as rotas dos agentes e inicia os turnos; retorna a lista de falhas.
- `OrchestratorEngine.run_agent_turn(node, ...)` executa ou retoma um agente, guardando o lease do worktree durante o turno.
- `HybridAgentDriver.execute(node, ...)` chama a CLI ou API definida pela configuração e retorna um `DriverResult`.

Essas rotinas podem chamar provedores, gastar cota e alterar worktrees. Para uso normal, prefira `orch "prompt"` ou `orch run --headless "prompt"`; o exemplo offline 06 mostra o fluxo de Git e Merge Gate sem invocar `HybridAgentDriver`.

## Comandos do CLI

Os exemplos de API acima não substituem o fluxo normal do CLI:

| Comando | Uso |
| --- | --- |
| `orch init` | Cria `.orch/`, adiciona a pasta ao `.gitignore` e gera `agents.yaml` somente se ainda não existir. |
| `orch trust` | Aprova o hash SHA-256 do `agents.yaml` local quando ele define `merge_gate`, `security`, `command`, `base_url` etc. |
| `orch doctor` | Mostra disponibilidade de CLIs, presença das variáveis de API e backend de storage ativo. |
| `orch history` | Lista histórico; `--by-model`, `--export md` e `--export json` alteram a visualização. |
| `orch clean` | Mostra worktrees antigos candidatos à remoção. É prévia. |
| `orch clean --apply` | Remove somente worktrees limpos, integrados e sem lease ativo. |
| `orch coordination serve` | Inicia o serviço de leases, Blackboard e estado de workspace. Pode usar ACL de clientes com `ORCH_COORDINATION_CLIENTS_FILE`. Consulte a [seção de coordenação](../README.md#executar-uma-tarefa). |
| `orch workspace run --manifest orch-workspace.yaml` | Executa tarefas declaradas em vários repositórios respeitando dependências, limites de concorrência e Merge Gate. `--run-id` escolhe ID compartilhável e `--resume` entra/retoma o run. |
| `orch workspace plan --manifest orch-workspace.yaml --goal <objetivo>` | Gera um DAG revisável com o modelo `triage_router`; não executa as tarefas. |
| `orch workspace status --manifest orch-workspace.yaml --run-id <id>` | Mostra estado, branches, resumo, erros e artefatos de um run multi-repositório. |
| `orch workspace merge --manifest orch-workspace.yaml --run-id <id> <tarefas...>` | Integra explicitamente as branches selecionadas em ordem de dependência, repetindo o Merge Gate. |
| `orch workspace recover --manifest orch-workspace.yaml --run-id <id>` | Reconcilia merges que possam ter sido interrompidos; `--rollback` reverte apenas commits comprovados em HEAD limpo. |
| `orch workspace ui --manifest orch-workspace.yaml --run-id <id>` | Abre o painel Textual para acompanhar tarefas, consultar diffs e integrar pré-requisitos. |
| `orch workspace web --manifest orch-workspace.yaml --run-id <id>` | Abre um painel Web local somente leitura para acompanhar o progresso do run. |
| `orch "prompt"` | Abre a TUI e inicia o trabalho. |
| `orch run --headless "prompt"` | Executa uma tarefa sem TUI e termina com status de sucesso/falha. Pode chamar provedores configurados, consumir cota e modificar worktrees. |

O fluxo que envia trabalho a um modelo é deliberadamente separado dos exemplos offline: configure as credenciais, confira as rotas em `agents.yaml` e só então rode `orch run`.
