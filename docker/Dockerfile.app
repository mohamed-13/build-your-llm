# Build Your LLM: the app image (UI + API + CPU trainer + Modal client).
# GPU training happens in the user's cloud (Modal) or, later, in the CUDA trainer image (M5).

# ---- 1. build the web UI
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# ---- 2. Python app
FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 \
    BYOLLM_DATA_DIR=/data BYOLLM_HOST=0.0.0.0 BYOLLM_PORT=3000 \
    BYOLLM_WEB_DIR=/app/web/dist HF_HOME=/data/hf-cache
WORKDIR /app
COPY trainer/ trainer/
COPY server/ server/
RUN cd server && uv sync --no-dev --frozen
COPY --from=web /web/dist web/dist

# Inside the container the app listens on 0.0.0.0, but compose publishes it on 127.0.0.1 only.
# BYOLLM_TRUST_CONTAINER tells the app that the port mapping (not the bind address) limits exposure.
ENV BYOLLM_TRUST_CONTAINER=1
EXPOSE 3000
VOLUME ["/data"]
CMD ["/app/server/.venv/bin/byollm", "up"]
