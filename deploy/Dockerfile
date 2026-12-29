FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid 1000 orch && useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin orch \
    && mkdir -p /var/lib/orch /workspace && chown orch:orch /var/lib/orch /workspace
WORKDIR /workspace

# Test image (CI only): source tree, tests and dev tools. Build with --target test.
FROM base AS test
COPY pyproject.toml README.md agents.yaml ./
COPY orch ./orch
COPY tests ./tests
COPY tools ./tools
COPY deploy/k8s ./deploy/k8s
COPY .github/workflows ./.github/workflows
RUN pip install --no-cache-dir -e ".[dev,postgres]" && chown -R orch:orch /workspace
USER orch
ENTRYPOINT ["orch"]

# Worker image: minimal runtime without PostgreSQL driver for headless agent runs.
FROM base AS worker
COPY pyproject.toml README.md /tmp/orch-src/
COPY orch /tmp/orch-src/orch
RUN pip install --no-cache-dir "/tmp/orch-src" && rm -rf /tmp/orch-src
USER orch
ENTRYPOINT ["orch"]
CMD ["run", "--headless"]

# Coordination / full runtime image (default): includes PostgreSQL driver and migration tools.
FROM base AS coordination
COPY pyproject.toml README.md /tmp/orch-src/
COPY orch /tmp/orch-src/orch
COPY tools /opt/orch/tools
RUN pip install --no-cache-dir "/tmp/orch-src[postgres]" && rm -rf /tmp/orch-src
USER orch
ENTRYPOINT ["orch"]
CMD ["run", "--headless"]

FROM coordination AS runtime
