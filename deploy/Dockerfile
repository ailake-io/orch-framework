FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml README.md agents.yaml ./
COPY orch ./orch

RUN pip install --no-cache-dir -e ".[all]"

EXPOSE 8765
ENTRYPOINT ["orch"]
CMD ["run", "--headless"]
