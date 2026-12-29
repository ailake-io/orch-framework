# orch

Orquestrador local de tarefas de desenvolvimento com provedores de IA, Git Worktrees, histórico SQLite e uma interface Textual.

## Instalação

Requer Python 3.11+ e Git. No repositório do projeto:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[all,dev]"
orch doctor
orch init
```

Para usar somente o CLI headless, sem instalar Textual, use `pip install -e ".[dev]"`. A dependência da TUI é opcional (`pip install -e ".[tui,dev]"`).

Configure em `agents.yaml` os provedores que pretende usar e as respectivas credenciais no ambiente. `orch doctor` mostra CLIs e variáveis de API detectadas.

Um `agents.yaml` do repositório que define `merge_gate`, `security` ou `providers.*.binary` pode executar comandos na sua máquina; por isso só é aceito depois de aprovado com `orch trust` (o hash do arquivo fica em `~/.orch/trusted.json` e qualquer alteração exige nova aprovação). `orch init` aprova automaticamente o arquivo que ele próprio cria. Em ambientes descartáveis (CI, container com seu próprio checkout) use `ORCH_TRUST_LOCAL_CONFIG=1`.

O projeto precisa ter ao menos um commit Git antes de executar tarefas, pois cada agente recebe um worktree baseado nesse commit.

## Executar uma tarefa

```bash
orch "Corrigir a validação do endpoint de cadastro"
```

O comando abre a TUI. Também é possível executar uma tarefa sem interface, útil para jobs locais e CI:

```bash
orch run --headless "Corrigir a validação do endpoint de cadastro"
```

O modo headless requer um prompt e termina com código diferente de zero se algum agente falhar. Por padrão os agentes executam em sequência (backend, frontend, worker-fast, qa conforme `routing_policy.roles`): cada um faz só a sua parte e parte da branch do anterior, então a branch do último agente contém o trabalho de todos. Com `--parallel` (ou `routing_policy.parallel: true`), o planejador gera um DAG (`depends_on`) para executar agentes independentes em paralelo em worktrees isolados e combinar (*fan-in*) suas branches antes do QA ou da integração final. Para coordenar tarefas em vários repositórios ou pacotes de monorepo, use `orch workspace plan`. Antes dos agentes, um agente planejador (modelo do `triage_router`, `routing_policy.planner`, padrão ligado) recebe o pedido do usuário e devolve uma tarefa concreta para cada agente e os critérios de aceite. Com mais de dois agentes ele também escolhe só os de que a meta precisa (`routing_policy.auto_triage`); `--roles backend,qa` fixa os agentes manualmente. O QA escreve testes para cada critério e termina com `APPROVED` ou `REJECTED: motivo`; uma rejeição, ou testes do QA falhando, volta ao último desenvolvedor, que continua a partir da branch do QA, e o QA confere de novo (`routing_policy.max_review_rounds`, padrão 1). Se a rejeição persistir, o run falha. Cada agente recebe o diff do anterior. Cada prompt traz também um `TEAM STATUS` com o papel, o status, a branch e o último resumo (ou erro) de cada outro agente, para que saibam o que os colegas fizeram, estão fazendo ou quebraram. Se um agente falhar, ele é executado de novo no próprio worktree (o trabalho parcial fica) com o erro no prompt, para ver o que falta e continuar (`routing_policy.max_agent_retries`, padrão 1); só se ainda falhar o pipeline para e os agentes seguintes ficam `SKIPPED`. Com `--headless --merge`, se todos passarem, a branch final (que contém o trabalho de todos) é integrada pelo Merge Gate. A TUI mostra o status dos agentes, erros, histórico e diffs. Selecione um agente em `MERGE_READY` e use `Ctrl+M` para integrar a branch depois que o Merge Gate passar. Para acompanhamento e controle por navegador ou REST API, execute `orch web` (painel autenticado com token Bearer, envio de tarefas sequenciais/paralelas, merge, sync, cancelamento e webhooks opcionais assinados via `deployment.webhook_url`). Para mapas AST nativos em TypeScript/JS/Go/Rust/Java além do Python, instale o extra opcional `pip install -e ".[ast]"`.

`deployment.worktree_pool_size` limita quantos agentes podem executar ao mesmo tempo. Uma nova tarefa para um agente que já está ativo é recusada e registrada. Os leases ficam em um SQLite do usuário (`$XDG_STATE_HOME/orch-framework/coordination.db`, ou `~/.local/state/orch-framework/coordination.db`) e usam a URL `origin` para reconhecer clones do mesmo projeto na mesma máquina e conta. Configure `ORCH_COORDINATION_DB` para apontar ambientes locais/containers ao mesmo arquivo; o Compose usa `/workspace/.orch/coordination.db`, então para compartilhar os leases com o host defina `ORCH_COORDINATION_DB="$PWD/.orch/coordination.db"` no host. `ORCH_COORDINATION_NAMESPACE` define uma identidade comum se os clones não compartilham a mesma URL `origin`. Clones em máquinas diferentes precisam de um serviço de coordenação comum; SQLite local não coordena hosts.

O serviço HTTP pode ser executado na própria máquina para testar o caminho de coordenação remota entre processos ou clientes locais. O exemplo abaixo cria um segredo com acesso restrito, usa o banco persistente padrão e inicia o serviço apenas em loopback:

```bash
install -d -m 700 "$HOME/.config/orch-framework"
umask 077
cat > "$HOME/.config/orch-framework/coordination.env" <<EOF
ORCH_COORDINATION_TOKEN=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
ORCH_COORDINATION_URL=http://127.0.0.1:8766
ORCH_COORDINATION_DB="$HOME/.local/state/orch-framework/coordination.db"
EOF
set -a
source "$HOME/.config/orch-framework/coordination.env"
set +a
orch coordination serve --host 127.0.0.1 --port 8766
```

Gere esse arquivo uma vez e reutilize o mesmo token no serviço e nos clientes. Se ele já existir, não execute novamente o bloco de criação para não substituir o segredo em uso.

Deixe esse processo em execução. Em cada terminal cliente, carregue o mesmo arquivo antes de iniciar o `orch`:

```bash
set -a
source "$HOME/.config/orch-framework/coordination.env"
set +a
orch run --headless "Sua tarefa"
```

O banco fica no estado do usuário; `ORCH_COORDINATION_DB` pode apontar para outro caminho persistente. O serviço local usa HTTP somente em `127.0.0.1`/`localhost`; isso não permite acesso de outras máquinas.

Para coordenar máquinas diferentes, execute o serviço em um host acessível pela rede e use HTTPS com certificado confiável. O serviço compartilha leases, eventos do Blackboard e runs/artefatos de workspace entre clones autorizados. Você pode terminar TLS em um proxy que encaminhe para o serviço em `127.0.0.1`, ou fornecer certificados diretamente ao serviço:

```bash
orch coordination serve --host 0.0.0.0 --port 8766 \
  --certfile /caminho/fullchain.pem --keyfile /caminho/privkey.pem
```

O serviço de coordenação suporta autenticação por token administrativo, ACL SHA-256 (`ORCH_COORDINATION_CLIENTS_FILE`), JWT HS256 (`ORCH_COORDINATION_JWT_SECRET` / `_FILE`), JWT assimétrico OIDC/JWKS (`ORCH_COORDINATION_JWKS_URL` com extra `orch-ai[oidc]`) e mTLS (`--ca-file`, com `ORCH_COORDINATION_CLIENT_CERT`/`KEY`/`CA_FILE` nos clientes). Para execução contínua em servidor Linux com múltiplas sessões anexáveis, use `orch daemon start` (socket Unix `0600`, template systemd em [`deploy/orch-daemon.service`](deploy/orch-daemon.service)) e `orch daemon status|create|dispatch|close`. Para Kubernetes (com suporte a `runtimeClassName: gvisor|kata` e mTLS/JWT), consulte [`deploy/k8s/README.md`](deploy/k8s/README.md). Para isolar também agentes CLI em container Docker, defina `security.cli_container_image` em `agents.yaml`.

Para hospedar em um servidor Linux, o projeto inclui uma implantação com Docker Compose e Caddy, que emite e renova o certificado TLS automaticamente. Consulte [`deploy/README.md`](deploy/README.md) para configurar DNS, ACL, segredos persistentes e clientes.

Em cada cliente, configure `ORCH_COORDINATION_URL` com a URL HTTPS e um token próprio de pelo menos 32 caracteres. Sem ACL, `ORCH_COORDINATION_TOKEN` continua aceito como token administrativo legado. Para clientes separados, mantenha esse token apenas no servidor e defina `ORCH_COORDINATION_CLIENTS_FILE` com hashes SHA-256 dos tokens dos clientes:

```json
{
  "clients": [
    {
      "id": "backend-worker",
      "token_sha256": "<sha256-do-token-do-cliente>",
      "namespaces": ["repo:*", "workspace:*"],
      "permissions": ["leases", "blackboard", "workspace"]
    }
  ]
}
```

Use `repo:*` ou `workspace:*` para permitir todos os namespaces daquele tipo; `*` permite todos. As permissões disponíveis são `leases`, `blackboard` e `workspace`. Gere um token diferente para cada cliente, calcule seu hash com `printf %s "$TOKEN" | sha256sum` e proteja o arquivo ACL (`chmod 600`). O namespace separa dados e a ACL autoriza acesso; não distribua o token administrativo do servidor. As operações remotas incluem leases de worktree/capacidade/arquivo, eventos do Blackboard, estado de workspace com revisão CAS e artefatos de até 128 KiB. O histórico de modelos local fica em SQLite por padrão ou em PostgreSQL (isolado por namespace) quando `ORCH_DATABASE_URL` está configurado; em modo `server`/`cloud` ou `ORCH_ENV=production`, o SQLite é recusado (*fail-closed*). O serviço de coordenação usa SQLite localmente e exige PostgreSQL em produção via `ORCH_COORDINATION_DATABASE_URL` (e extra `postgres`). Ele expira dados após 90 dias, aceita até 250.000 eventos e 256 runs por namespace, limita cada estado a 512 KiB e os artefatos a 512 arquivos/64 MiB por run; o SQLite tem teto global de 5 GiB. O rate limit de 600 req/min fica em memória do processo com SQLite e é compartilhado entre réplicas pelo banco com PostgreSQL (`/readyz` também é limitado) e o servidor aceita 64 requisições simultâneas por processo. `/readyz` verifica o banco e `/metrics` fornece métricas Prometheus autenticadas. Os padrões podem ser ajustados no ambiente do serviço. Sem certificados, o servidor recusa binds fora de loopback, a menos que `--trusted-proxy` esteja habilitado atrás de um proxy HTTPS privado. O guia de deploy cobre PostgreSQL, backup/restauração, rotação de tokens e medição de capacidade (`tools/coordination_load_test.py`). Para encerrar o serviço em primeiro plano, use `Ctrl+C`.

Para inspecionar worktrees antigos, rode `orch clean` (somente prévia). `orch clean --apply` remove apenas branches `ai/*` já integradas e worktrees limpos sem lease ativo; mudanças pendentes ou arquivos de configuração runtime alterados são mantidos. Para reduzir a latência do primeiro turno e reutilizar caches de dependências (como `.venv` ou `node_modules`) de forma isolada, configure `deployment.shared_cache_paths` (aprovado por `orch trust`) e rode `orch prewarm`. Para tracing OpenTelemetry opcional, instale `pip install -e ".[otel]"` (ou defina `ORCH_OTEL_JSONL_PATH` para exportar spans em JSONL local).

Veja [exemplos executáveis](examples/README.md) para configuração, Blackboard e histórico, ferramentas de workspace, mapa do repositório, leases e ciclo de worktree. Os exemplos usam dados temporários e não chamam provedores de IA. Para uma tarefa real, configure credenciais e execute `orch run` ou `orch run --headless`.

Se o Merge Gate falhar, o branch é preservado. Corrija e faça commit das mudanças no worktree do agente; depois use `/gate <agente>` para repetir as verificações e `/merge <agente>` para integrar. Para pedir ao agente que continue explicitamente nesse branch, use `@<agente> <instrução>`. Uma nova tarefa normal não redefine branches ainda não integrados nem worktrees com alterações locais, para não descartar trabalho pendente.

## Workspace com vários repositórios

Para coordenar backend, frontend e outros repositórios, crie um manifesto `orch-workspace.yaml` com os caminhos, tarefas e dependências. O exemplo [`orch-workspace.example.yaml`](orch-workspace.example.yaml) pode ser copiado e ajustado. Cada tarefa escolhe um papel existente no `agents.yaml` do repositório e pode declarar arquivos em `artifacts`; esses arquivos só são compartilhados com tarefas dependentes depois que o Merge Gate passar.

```bash
orch workspace run --manifest orch-workspace.yaml
orch workspace run --manifest orch-workspace.yaml --run-id 8f4a31c209d1
orch workspace run --manifest orch-workspace.yaml --resume 8f4a31c209d1 --worker-slots 1
orch workspace plan --manifest orch-workspace.yaml --goal "Implementar autenticação ponta a ponta"
orch workspace status --manifest orch-workspace.yaml --run-id <id>
orch workspace merge --manifest orch-workspace.yaml --run-id <id> backend-contract frontend-integration
orch workspace ui --manifest orch-workspace.yaml --run-id <id>
orch workspace web --manifest orch-workspace.yaml --run-id <id>
orch workspace recover --manifest orch-workspace.yaml --run-id <id>
```

O executor cria um worktree e uma branch próprios por tarefa, executa tarefas independentes em paralelo dentro do run respeitando `max_parallel` e o limite compartilhado por processo/host, e salva resultados em `.orch/workspace-runs/<id>/`. Sem coordenação remota, `--resume` repete tarefas com falha ou interrompidas no mesmo host e manifesto; no modo remoto, vários workers podem reivindicar tarefas do mesmo run compartilhado. O comando `plan` usa o `triage_router` configurado para produzir um manifesto separado, que deve ser revisado antes da execução. A TUI de workspace atualiza o resumo e a barra de progresso a cada 1,5 s, mostra status por tarefa, repositório, função, branch, dependências, tentativas e erros, além de permitir inspecionar diffs e integrar uma tarefa com seus pré-requisitos (`Ctrl+M`). Use `Ctrl+R` para atualizar os detalhes e o diff da tarefa selecionada; instale `orch-ai[tui]` para usar a interface.

Para acompanhar o run em uma página visual, execute `orch workspace web --manifest orch-workspace.yaml --run-id <id>`. O `orch` abre o navegador e atualiza o painel a cada 2,5 s; use `--no-browser` para apenas imprimir o endereço, `--host` para escolher um endereço de loopback ou `--port 0` para selecionar uma porta livre. O serviço existe somente enquanto o comando está rodando, aceita conexões apenas da máquina local e não oferece ações de edição ou integração. Encerre-o com `Ctrl+C` no terminal.

Em tarefas dependentes no mesmo repositório (incluindo pacotes de um **monorepo** declarados com `subdir` e/ou `scope`), o novo worktree parte da branch da primeira tarefa predecessora e integra (*fan-in*) as demais branches predecessoras do mesmo repositório; o `PathJail` permite ler todo o repositório mas restringe escritas ao `scope`/`subdir` configurado. Entre repositórios distintos, o compartilhamento de arquivos ocorre somente pelos `artifacts` declarados. Para workers em máquinas diferentes, use caminhos relativos idênticos no manifesto, clones com os mesmos remotes `origin`, serviço de coordenação remoto e um token com permissão `workspace`, `leases` e `blackboard` nos namespaces necessários. Inicie o controlador com um `--run-id` escolhido e execute `--resume <id>` nos demais workers. As branches passam pelo Merge Gate e são publicadas em `origin` para que workers e o host de integração as encontrem; cada cliente precisa de credenciais Git para leitura e push dessas branches. `max_parallel` limita tarefas no run e `--worker-slots` limita quantas cada worker reserva por vez (padrão 1 no modo distribuído). O estado compartilhado usa revisão CAS, reserva de tarefas por lease e transporte dos artefatos declarados.

Mantenha o manifesto sem alterações entre `run`, `status`, `merge` e `recover`; o hash e os remotes dos repositórios são conferidos ao retomar. Antes de integrar, `workspace merge` valida todos os Merge Gates e worktrees. Se um processo cair durante o merge, `workspace recover` compara o diário com o HEAD e pode reconciliar um merge identificável; `--rollback` desfaz somente um merge comprovado quando o HEAD ainda é exatamente o commit esperado e o repositório está limpo. Integrações entre repositórios não são uma transação Git atômica; revise qualquer `RECOVERY REQUIRED`, `ROLLBACK SKIPPED` ou `ROLLBACK FAILED` antes de continuar.

## Provedores e permissões

Para rodar só com modelos locais, aponte o provedor `openrouter` para qualquer servidor compatível com a API OpenAI, por exemplo Ollama: `base_url: "http://localhost:11434/v1"`, modelos como `qwen3:8b` e `OPENROUTER_API_KEY=ollama`. Modelos locais são lentos; aumente `providers.openrouter.timeout_seconds` (padrão 120 s por requisição). Como `base_url` redireciona prompts e a chave, ele também exige `orch trust`.

### Qualquer provedor de IA

O nome do provedor em `providers` é livre. Para cada um, informe o protocolo (`api`), o endereço (`base_url`) e a variável com a chave (`api_key_env`):

```yaml
providers:
  groq:                      # qualquer API compatível com OpenAI: Groq, Together, Mistral, DeepSeek,
    auth: api_key            # Fireworks, xAI, vLLM, LM Studio, gateways corporativos...
    base_url: "https://api.groq.com/openai/v1"
    api_key_env: GROQ_API_KEY   # padrão: <NOME>_API_KEY
    models: {fast: "llama-3.3-70b-versatile"}
  ollama:                    # local: sem chave quando base_url é localhost
    auth: api_key
    base_url: "http://localhost:11434/v1"
    timeout_seconds: 600
    models: {fast: "qwen3:8b"}
  corp-claude:               # gateway/proxy que fala o protocolo da Anthropic
    auth: api_key
    api: anthropic           # openai (padrão) | anthropic | gemini
    base_url: "https://llm.minhaempresa.com"
    api_key_env: CORP_LLM_KEY
    models: {balanced: "claude-sonnet-5"}
routing_policy:
  roles:
    architect_and_backend: {provider: corp-claude, tier: balanced}
    qa_and_tests: {provider: groq, tier: fast}
```

Os nomes `claude`/`anthropic`, `gemini`, `openai`/`codex` e `openrouter` já trazem protocolo, endereço e chave padrão. Um nome novo exige `base_url`, para a chave nunca ir a um endpoint padrão por engano. Com `auth: cli_login`, qualquer nome pode usar uma das CLIs suportadas, escolhida por `api` (`anthropic` → Claude Code, `gemini` → Gemini CLI, `openai` → Codex). `orch doctor` mostra protocolo, endereço e se a chave de cada provedor configurado está definida. `base_url` e `api_key_env` exigem `orch trust`, pois decidem para onde prompts e chaves são enviados. Modelos sem suporte a chamadas de ferramentas também funcionam: com `tools: false` (ou automaticamente, quando a API recusa ferramentas) o orch envia os arquivos mais relevantes no prompt e aplica as mudanças que o modelo devolve em blocos `=== EDIT ===`/`=== FILE ===`, sempre pelo mesmo jail de caminhos; arquivos existentes só mudam por edição pontual.

Qualquer outra CLI de agente (aider, opencode, goose...) entra com `command`, executado no worktree. O prompt vai por stdin e num arquivo temporário privado (`{prompt_file}`); `{model}` é substituído; `env_passthrough` lista as variáveis que a CLI pode ver (as demais são removidas) e `env` fixa variáveis próprias. Todos exigem `orch trust`. O orch não intercepta os comandos de shell dessas CLIs (`blocked_commands` não se aplica), então negue shell na própria CLI e evite modos de autoaprovação:

```yaml
providers:
  aider:
    command: ["aider", "--yes-always", "--no-git", "--model", "{model}", "--message-file", "{prompt_file}"]
    env_passthrough: [OPENAI_API_KEY]
    models: {balanced: "gpt-5-mini"}
  opencode:
    # mensagem antes de -f (aceita vários arquivos). Negue bash/webfetch e leitura fora do worktree com "deny": no modo "ask" o opencode rejeita sozinho e encerra a sessão
    command: ["opencode", "run", "--pure", "-m", "{model}", "Siga as instruções do arquivo anexado.", "-f", "{prompt_file}"]
    env: {OPENCODE_CONFIG_CONTENT: '{"permission": {"bash": "deny", "webfetch": "deny", "external_directory": "deny"}}'}
    env_passthrough: [HOME]  # login do opencode em ~/.local/share/opencode
    models: {balanced: "opencode/deepseek-v4.1-flash-free"}
```

Provedores via `command` não informam uso de tokens; a auditoria mostra 0 para eles.

Para autenticação por API, os agentes recebem ferramentas limitadas a listar (`list_files`), buscar código (`search_code`), ler inteiro ou por intervalo de linhas (`read_file`), inspecionar diffs (`git_diff`), editar trechos (`edit_file`), escrever (`write_file`), remover arquivos (`delete_file`), publicar contratos (`publish_contract`), ler deltas (`get_delta_events`) e inspecionar artefatos de colegas (`read_peer_artifact`) no próprio worktree/pool. O jail bloqueia caminhos externos, metadados Git/Orch, arquivos de credenciais/chaves privadas e arquivos de controle protegidos (`agents.yaml`, `orch-workspace.yaml`, `.github/workflows/*`), além de recusar gravação de placeholders `[REDACTED:...]`; o redator remove segredos detectados (incluindo credenciais em URIs, tokens Bearer e atribuições de alta entropia) antes de enviar conteúdo lido ao provedor. Essas ferramentas de API não executam comandos de shell; os comandos de qualidade são definidos pelo operador em `merge_gate.commands`. O limite opcional `routing_policy.max_cost_usd` interrompe a sessão se o gasto estimado (incluindo planejador e `cache_creation_input_tokens`) atingir o teto configurado, e um circuit breaker por provedor evita retentativas repetidas durante indisponibilidades.

Para autenticação por CLI, o `orch` envia apenas um ambiente reduzido ao processo filho. Claude recebe somente ferramentas de arquivo, usa `--restricted` para limitar ferramentas integradas ao diretório de trabalho e carrega apenas configurações gerenciadas e as passadas explicitamente; consulte a [referência da CLI Claude](https://code.claude.com/docs/en/cli-reference#cli-flags). Esse modo exige Claude Code v2.1.248 ou posterior e não é um sandbox do sistema operacional. Gemini usa `auto_edit` e ativa o [sandbox nativo](https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/sandbox.md) quando o executável Docker e o daemon estão acessíveis. Codex roda `codex exec` não interativo com `workspace-write`, sem aprovações, e ignora configurações do usuário ([sandbox Codex](https://developers.openai.com/codex/security)). `security.gemini_cli_sandbox` aceita `required` (padrão), `auto` ou `disabled`. O modo `required` falha fechado se Docker ou o daemon não estiver disponível; `auto` permite continuar só com as confirmações nativas da CLI. Esses controles são específicos de cada ferramenta e não formam um sandbox comum do sistema operacional. O `orch clean` lista candidatos sem apagar; `orch clean --apply` remove somente worktrees limpos, mesclados e sem lease ativo, preservando alterações e branches pendentes. As CLIs precisam oferecer as opções de isolamento usadas pelo `orch`; use `orch doctor` para conferir a instalação.

O servidor MCP suporta transporte `http` (padrão, em `127.0.0.1`) e `stdio` (`deployment.mcp_transport: stdio`, executando `orch mcp stdio --agent <id>` por subprocesso sem abrir porta de rede). No modo HTTP, exige um token de capacidade secreto por agente (`Authorization: Bearer <token>`, gravado com permissão `0600` e revogado ao fim de cada turno), valida `Host` de loopback e recusa requisições cross-origin (`Origin`) para bloquear CSRF/DNS rebinding. Mantenha-o em loopback e não o exponha diretamente à rede sem TLS e controle de acesso dedicado.

## Merge Gate

Antes de marcar uma branch como pronta e novamente antes do merge, o `orch` executa `git diff --check` e cada comando configurado, na pasta do agente. Os comandos são listas de argumentos e não passam por um shell. `orch init` sugere verificações Python, Node, Go e Rust quando reconhece esses projetos.

Exemplo em `agents.yaml`:

```yaml
merge_gate:
  commands:
    - ["python", "-m", "pytest", "-q"]
    - ["ruff", "check", "."]
  timeout_seconds: 600
  max_fix_attempts: 2   # turnos extras em que o agente recebe a saída do gate para corrigir
```

Os comandos configurados devem ser confiáveis, pois executam código escrito pelo agente (por exemplo `conftest.py` ou scripts do `package.json`). Por padrão o gate roda com um `HOME` temporário (`merge_gate.isolate_home: true`), o que tira do alcance `~/.ssh`, `~/.aws` e tokens das CLIs referenciados via `$HOME`; caminhos absolutos ainda são legíveis pelo seu usuário. Para isolamento real defina `merge_gate.container_image` (ex.: `python:3.12-slim`): cada comando roda via `docker run --network=none` só com o worktree montado. A imagem precisa já conter as dependências do projeto. `security.require_merge_gate: true` bloqueia integração quando uma verificação falha ou não há comandos configurados.

Um agente que termina sem alterar nenhum arquivo recebe mais uma tentativa; se de novo não alterar nada e não responder `NO_CHANGES_NEEDED` (papel sem nada a fazer), o turno falha em vez de passar um branch vazio adiante.

## Docker

O container é um executor de tarefa única, não um daemon. Por padrão, o Compose fixa todos os agentes no OpenRouter; defina `OPENROUTER_API_KEY` e `ORCH_PROMPT`. Para outro provedor, defina `ORCH_PINNED_PROVIDER` (`claude`, `gemini` ou `codex`) e a chave correspondente. Use `ORCH_PINNED_PROVIDER=multi` para usar as rotas de `agents.yaml` e fornecer todas as respectivas chaves.

```bash
export ORCH_PROMPT="Corrigir a validação do endpoint de cadastro"
export ORCH_UID="$(id -u)" ORCH_GID="$(id -g)"
docker compose -f deploy/docker-compose.yml run --rm orch-worker
```

O serviço não publica a porta MCP no host; as ferramentas MCP, quando usadas, ficam dentro do container.

## Verificação local

Com as dependências de desenvolvimento instaladas, rode:

```bash
ruff check orch tests
pytest
```

O Merge Gate configurado em `agents.yaml` também executa compilação, Ruff e pytest. O workflow do GitHub roda essas verificações em Python 3.11–3.15 e valida a imagem e o executor headless do Compose.

## Histórico

```bash
orch history
orch history --agent backend --status completed --file orch/router.py --limit 20
orch history --by-model --provider claude
orch history --export md --session sess-1234abcd
```

O histórico de modelos guarda registros por turno (encadeados via `parent_event_id` entre planejamento, execução, retries e rodadas de revisão QA); os eventos operacionais do Blackboard ficam em armazenamento separado. `orch history` aceita filtros por `--agent`, `--provider`, `--model`, `--session`, `--status`, `--file` e `--limit`. `history.enabled: false` deixa de gravar novos registros de modelo; `history.track_diffs: false` omite arquivos tocados e estatísticas de diff, preservando uso/custo; `history.retention_days` (1–36500, padrão 90) remove registros de modelo vencidos na inicialização do orquestrador. A retenção não apaga eventos do Blackboard.
