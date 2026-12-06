# Serviço remoto de coordenação

Este Compose sobe o serviço de coordenação e um proxy Caddy com HTTPS automático. Ele persiste o banco SQLite em um volume Docker, mantém o servidor HTTP em uma rede interna acessível apenas pelo Caddy e expõe somente as portas 80/443 do proxy. A opção `--trusted-proxy` libera o bind HTTP dentro dessa rede privada; não publique a porta 8766 no host.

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

Copie `deploy/.env.example` para `deploy/.env`, edite `ORCH_COORDINATION_DOMAIN` para o domínio real e inicie os serviços:

```bash
cp deploy/.env.example deploy/.env
# Edite deploy/.env e defina o domínio DNS público.
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml up -d --build
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml ps
```

Caddy precisa alcançar a internet para emitir o certificado. Para acompanhar a inicialização e verificar TLS:

```bash
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml logs -f caddy orch-coordination
curl --fail https://SEU_DOMINIO/healthz
```

O endpoint `/healthz` responde `200` sem autenticação e não expõe estado interno. O Compose reinicia ambos os serviços após reinicialização do host. O volume `coordination_data` contém o SQLite; inclua-o no plano de backup do host. Os volumes `caddy_data` e `caddy_config` guardam certificados e estado do proxy.

O serviço expira eventos, runs/artefatos de workspace e leases vencidos depois de 90 dias, executando a limpeza na inicialização e a cada hora. Por namespace, são aceitos até 250.000 eventos retidos e 256 runs, cada estado com no máximo 512 KiB; por run, até 512 artefatos com no máximo 64 MiB somados (cada artefato continua limitado a 128 KiB). O banco SQLite tem limite global padrão de 5 GiB. O servidor processa até 64 requisições simultâneas, limita cada cliente a 600 requisições por minuto e encerra conexões inativas após 15 segundos. Ajuste esses padrões no `deploy/.env`; a API responde `429` ao atingir limites de quantidade/requisições, `413` ao exceder cotas por objeto/run e `507` quando o banco atingir o limite global.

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

O serviço valida permissões separadas (`leases`, `blackboard`, `workspace`) e a ACL precisa cobrir os namespaces `repo:<hash>` e `workspace:<hash>` usados pelo manifesto. Reinicie o serviço após alterar o arquivo ACL para carregar as novas autorizações:

```bash
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml restart orch-coordination
```

## Parar e remover

```bash
docker compose --env-file deploy/.env -f deploy/coordination-compose.yml down
```

`down` preserva os volumes. Para removê-los também, seria necessário usar `down -v`; isso apaga o banco de coordenação e os certificados armazenados.
