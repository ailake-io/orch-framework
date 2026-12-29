# Deploy em Kubernetes (`orch`)

Manifestos endurecidos para executar o serviço de coordenação (`orch-coordination`) e workers efêmeros (`orch-worker`) em Kubernetes:

- [`coordination-deployment.yaml`](coordination-deployment.yaml): Deployment com 2 réplicas, `ORCH_ENV=production` (PostgreSQL obrigatório), TLS + mTLS (`--ca-file`), JWT HS256 (`ORCH_COORDINATION_JWT_SECRET_FILE`), `readOnlyRootFilesystem: true`, `drop: ["ALL"]`, `seccompProfile: RuntimeDefault`, probes `/healthz` e `/readyz` e `NetworkPolicy`.
- [`worker-job.yaml`](worker-job.yaml): `Job` efêmero (`ttlSecondsAfterFinished: 3600`, `automountServiceAccountToken: false`) para `orch run --headless --parallel`, pronto para mTLS (`ORCH_COORDINATION_CLIENT_CERT`/`KEY`/`CA_FILE`) e opcionalmente `runtimeClassName: gvisor` ou `kata` para isolamento em microVM.

## Pré-requisitos

Crie o namespace e os segredos antes de aplicar os manifestos:

```bash
kubectl create namespace orch
kubectl -n orch create secret generic orch-coordination-auth \
  --from-file=admin-token=./deploy/coordination-secrets/admin-token.txt \
  --from-file=clients.json=./deploy/coordination-secrets/clients.json \
  --from-literal=jwt-secret="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
kubectl -n orch create secret generic orch-coordination-db \
  --from-literal=database-url='postgresql://orch:SENHA@postgres:5432/orch_coordination?sslmode=require'
kubectl -n orch create secret tls orch-coordination-tls --cert=tls.crt --key=tls.key
kubectl -n orch create secret generic orch-coordination-ca --from-file=ca.crt=ca.crt
kubectl -n orch create secret generic orch-worker-mtls --from-file=ca.crt=ca.crt --from-file=tls.crt=worker.crt --from-file=tls.key=worker.key
kubectl -n orch create secret generic orch-worker-secrets \
  --from-literal=OPENROUTER_API_KEY='...' \
  --from-literal=ORCH_COORDINATION_TOKEN='...'
```

Aplique os manifestos:

```bash
kubectl apply -f deploy/k8s/coordination-deployment.yaml
kubectl apply -f deploy/k8s/worker-job.yaml
```
