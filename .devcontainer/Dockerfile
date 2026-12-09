FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Avoid cross-device hardlink issues when .venv lives on a Docker volume or bind mount.
ENV UV_LINK_MODE=copy

WORKDIR /workspace
