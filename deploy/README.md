# Serviço remoto de coordenação

Este Compose sobe um **PostgreSQL 17**, o serviço de coordenação (`orch-coordination`, com `ORCH_ENV=production`, falhando fechado contra SQLite) e um proxy **Caddy** com HTTPS automático. Também é possível apontar `ORCH_COORDINATION_DATABASE_URL` (ou `ORCH_COORDINATION_DATABASE_URL_FILE`) para um PostgreSQL gerenciado externo. O servidor HTTP e o banco ficam em uma rede interna acessível apenas pelo Caddy, e só as portas 80/443 do proxy são expostas. A opção `--trusted-proxy` libera o bind HTTP nessa rede; não publique a porta 8766 no host. O backend SQLite continua disponível apenas fora de produção (instâncias locais/dev com `orch coordination serve` sem `ORCH_ENV=production`).

## Requisitos do host

- Linux com Docker Engine e o plugin Docker Compose.
- Um nome DNS, por exemplo `coord.example.com`, apontando para o IP público do host.
- Portas TCP 80 e 443 acessíveis pela internet; UDP 443 é opcional para HTTP/3.
- Repositório do `orch-framework` clonado no host.

## Preparar segredos e ACL

Execute a partir da raiz do repositório. O token administrativo tem acesso total ao serviço; os workers usam tokens diferentes, guardados apenas como hashes no arquivo ACL.

```bash
install -d -m 700 deploy/coordination-secrets
umask 077
python -c 'import secrets; print(secrets.token_urlsafe(48))' > deploy/coordination-secrets/admin-token.txt
cp deploy/coordination-secrets/clients.example.json deploy/coordination-secrets/clients.json
```

Gere um token aleatório para cada worker, guarde o valor em um cofre de segredos ou no gerenciador de credenciais da máquina cliente e calcule o hash que vai no ACL:

```bash
python -c 'import secrets; print(secrets.token_urlsafe(48))'
printf %s 'TOKEN_DO_WORKER' | sha256sum
```

Substitua o hash de exemplo em `deploy/coordination-secrets/clients.json`. Crie uma entrada por cliente com um `id`, o `token_sha256`, os namespaces e as permissões necessárias. `repo:*` e `workspace:*` permitem todos os namespaces daquele tipo; prefira IDs específicos quando quiser limitar um cliente a projetos escolhidos. Para obter o namespace de um repositório local:

```bash
python -c 'from pathlib import Path; from orch.coordination import repository_namespace; print(repository_namespace(Path("/caminho/para/o/repo")))'
```

Restrinja a leitura dos segredos ao usuário do serviço (UID/GID 1000 no container):

```bash
sudo chown 1000:1000 deploy/coordination-secrets/admin-token.txt deploy/coordination-secrets/clients.json
sudo chmod 400 deploy/coordination-secrets/admin-token.txt deploy/coordination-secrets/clients.json
```

Os arquivos de segredo e o volume de dados são ignorados pelo Git. Não coloque tokens reais no repositório.

## Iniciar o endpoint HTTPS

Copie `deploy/.env.example` para `deploy/.env`, edite `ORCH_COORDINATION_DOMAIN` para o domínio real, defina uma senha forte em `ORCH_POSTGRES_PASSWORD` (atualizando também `ORCH_COORDINATION_DATABASE_URL`, ou aponte para um PostgreSQL externo) e inicie os serviços:

```bash
cp deploy/.env.example deploy/.env
chmod 600 deploy/.env
# Edite deploy/.env: defina o domínio DNS público e a senha do PostgreSQL.
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml up -d --build
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml ps
```

Caddy precisa alcançar a internet para emitir o certificado. Para acompanhar a inicialização e verificar TLS:

```bash
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml logs -f caddy orch-coordination
curl --fail https://SEU_DOMINIO/healthz
```

`/healthz` verifica que o processo está vivo; `/readyz` verifica a conexão com o banco. O endpoint Prometheus `/metrics` exige bearer token e expõe contagem de respostas por status, tempo total de requisições, conexões ativas e tamanho do banco. O Compose reinicia os serviços após reinicialização do host. Faça backups regulares e teste a restauração antes de depender do serviço:

```bash
deploy/backup-coordination.sh
deploy/verify-coordination-backup.sh backups/coordination/coordination-ARQUIVO.sqlite3
```

O backup SQLite usa a API consistente do SQLite; a verificação restaura uma cópia temporária e executa `PRAGMA integrity_check`. Com PostgreSQL, o host precisa de `pg_dump` com a mesma versão major ou mais nova que o servidor; o script gera um arquivo customizado e verifica se ele é legível. Teste também a restauração em um banco descartável com `pg_restore --dbname=URL_DO_BANCO_TEMPORARIO arquivo.dump`. Mantenha cópias fora do host e defina retenção/criptografia no destino. O volume mantém certificados Caddy.

Para executar diariamente às 02:00, configure um timer do host (cron, systemd ou equivalente) para chamar `deploy/backup-coordination.sh`; por padrão, o script conserva 30 dias (`ORCH_BACKUP_RETENTION_DAYS`) e grava em `backups/coordination` (`ORCH_BACKUP_DIR`). Sincronize esse diretório para armazenamento fora do host e monitore o resultado/exit code do timer.

O serviço expira eventos, runs/artefatos de workspace e leases vencidos depois de 90 dias, com limpeza na inicialização e a cada hora. Por namespace, são aceitos até 250.000 eventos retidos e 256 runs; cada estado tem limite de 512 KiB. Por run, são aceitos 512 artefatos e 64 MiB somados (cada artefato continua limitado a 128 KiB). O teto global de 5 GiB se aplica somente ao SQLite. O servidor processa até 64 requisições simultâneas e limita cada cliente a 600 requisições por minuto; o rate limit é persistido no banco e compartilhado entre instâncias. Ajuste os padrões no `deploy/.env`; a API responde `429` para cotas de quantidade/rate limit, `413` para cotas por objeto/run e `507` se o banco reportar falta de espaço.

### PostgreSQL

Instale a distribuição com o extra `postgres` (a imagem do serviço já inclui o driver), configure um PostgreSQL acessível pelo host do serviço e defina no `deploy/.env`:

```dotenv
ORCH_COORDINATION_DATABASE_URL=postgresql://orch:senha@db.example.net:5432/orch?sslmode=require
ORCH_COORDINATION_DATABASE_POOL_SIZE=32
```

Proteja o arquivo `.env` com permissões `0600` e use um usuário PostgreSQL dedicado com acesso apenas ao banco do orch. O serviço cria/atualiza as tabelas necessárias no primeiro start. `ORCH_COORDINATION_DATABASE_URL_FILE` pode apontar para um arquivo de segredo quando o caminho também estiver montado dentro do container. Para migrar um servidor existente, primeiro gere um backup SQLite com o serviço ativo; depois pare o serviço, defina a URL de destino e copie o backup para um banco PostgreSQL vazio:

```bash
deploy/backup-coordination.sh
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml stop orch-coordination
export ORCH_COORDINATION_DATABASE_URL='postgresql://orch:senha@db.example.net:5432/orch?sslmode=require'
python tools/migrate_coordination_sqlite_to_postgres.py backups/coordination/coordination-ARQUIVO.sqlite3
```

O script recusa tabelas de destino que já tenham dados e copia eventos, leases, estados, artefatos e rate limits em transação. Valide o serviço com `/readyz` e uma operação de leitura antes de reabrir os workers. Guarde o arquivo SQLite para rollback. Voltar a apontar para ele recupera o estado anterior à migração; dados gravados somente no PostgreSQL depois do cutover não voltam automaticamente ao SQLite. O histórico e estado local de cada clone continuam em SQLite.

Com PostgreSQL, o pool de conexões e o rate limit são compartilhados pelas réplicas. Configure `ORCH_COORDINATION_DATABASE_POOL_SIZE` considerando o limite de conexões do servidor e a quantidade de instâncias. O backend SQLite continua recomendado para uma instância única e pequena; PostgreSQL não elimina a necessidade de backup, monitoramento e teste de capacidade.

Para atualizar o servidor após uma alteração no código:

```bash
git pull --ff-only
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml up -d --build
```

## Configurar clientes

Em cada máquina cliente, instale a versão do projeto e configure a URL HTTPS e o token bruto correspondente à entrada ACL daquele cliente:

```bash
export ORCH_COORDINATION_URL=https://SEU_DOMINIO
export ORCH_COORDINATION_TOKEN='TOKEN_DO_WORKER'
```

Use um gerenciador de segredos ou um arquivo de ambiente fora do repositório, com permissões `0600`, para persistir essas variáveis. O token administrativo do servidor não deve ser distribuído aos workers. Os clientes também precisam de acesso Git para buscar e publicar branches em `origin` quando executarem workspaces distribuídos.

O serviço valida permissões separadas (`leases`, `blackboard`, `workspace`) e a ACL precisa cobrir os namespaces `repo:<hash>` e `workspace:<hash>` usados pelo manifesto. Para rotacionar um token sem interromper o cliente: gere um token novo e seu SHA-256, adicione-o como uma segunda entrada no ACL, reinicie o serviço, atualize o cliente, confirme `/readyz` e uma operação autorizada, remova a entrada antiga e reinicie novamente. Para revogação urgente, remova a entrada antiga e reinicie o serviço imediatamente. O token administrativo deve ser rotacionado atualizando o arquivo secreto e reiniciando o container.

## Medir capacidade

Execute o gerador de carga somente em staging com um namespace de teste autorizado. Ele grava eventos reais no Blackboard, então não use produção; os eventos seguem a retenção normal e contam para as cotas do namespace.

```bash
export ORCH_COORDINATION_URL=https://coord-staging.example.com
export ORCH_COORDINATION_TOKEN='TOKEN_DE_STAGING'
export ORCH_COORDINATION_NAMESPACE="repo:$(python -c 'import secrets; print(secrets.token_hex(12))')"
python tools/coordination_load_test.py --count 500 --concurrency 32
```

O relatório inclui throughput, latências p50/p95 e status HTTP. Repita com os mesmos limites para SQLite e PostgreSQL e aumente `--count`/`--concurrency` gradualmente; monitore `/metrics` durante a execução. O teste de CI também cobre disputa concorrente por leases em PostgreSQL, rate limit compartilhado entre instâncias de storage e rejeição quando o servidor atinge seu limite de handlers.

```bash
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml restart orch-coordination
```

## Parar e remover

```bash
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml down
```

`down` preserva os volumes. Para removê-los também, seria necessário usar `down -v`; isso apaga o banco de coordenação e os certificados armazenados.
