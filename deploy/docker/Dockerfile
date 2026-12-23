# syntax=docker/dockerfile:1
# Local RAG Platform: API, web chat, admin UI, inotify watcher (and optional MCP server).
#
#   docker compose up --build              # from the repository root, see compose.yaml
#
# Debian 13 base: the "code" extra (tree-sitter-language-pack) ships manylinux_2_38 wheels,
# which need glibc >= 2.38 (Debian 12 has 2.36).

ARG PYTHON_IMAGE=python:3.13-slim-trixie

FROM ${PYTHON_IMAGE} AS build
ARG EXTRAS=server,mcp,code
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m venv /opt/local-rag/.venv \
 && /opt/local-rag/.venv/bin/pip install ".[${EXTRAS}]"

FROM ${PYTHON_IMAGE}
LABEL org.opencontainers.image.title="local-rag" \
      org.opencontainers.image.description="Local, sovereign retrieval-augmented generation platform" \
      org.opencontainers.image.licenses="Apache-2.0"
# Unprivileged service account; fixed IDs so that bind-mounted data keeps stable ownership.
RUN groupadd --system --gid 10001 local-rag \
 && useradd --system --uid 10001 --gid local-rag --home-dir /var/lib/local-rag --shell /usr/sbin/nologin local-rag \
 && install -d -o local-rag -g local-rag -m 0750 /var/lib/local-rag \
 && install -d -m 0755 /etc/local-rag
COPY --from=build /opt/local-rag/.venv /opt/local-rag/.venv
COPY deploy/docker/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
ENV PATH=/opt/local-rag/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/var/lib/local-rag \
    LOCAL_RAG_CONFIG=/etc/local-rag/config.toml
USER local-rag
WORKDIR /var/lib/local-rag
VOLUME ["/var/lib/local-rag"]
EXPOSE 8780 8765
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=4 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8780/healthz', timeout=4).status == 200 else 1)"]
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["local-rag", "up"]
