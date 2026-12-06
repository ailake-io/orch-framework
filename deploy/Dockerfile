FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml README.md agents.yaml ./
COPY orch ./orch
COPY tests ./tests
COPY tools ./tools

RUN pip install --no-cache-dir -e ".[dev,postgres]"
RUN groupadd --gid 1000 orch && useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin orch \
    && mkdir -p /var/lib/orch \
    && chown -R orch:orch /workspace /var/lib/orch

USER orch

ENTRYPOINT ["orch"]
CMD ["run", "--headless"]
