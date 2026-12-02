# Multi-stage Headless Pure-CPU Production Dockerfile for Bakkai Mahjong AI Arena Server
FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential pkg-config ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Rust toolchain matching rust-toolchain.toml for building `bakkai_arena._native`
ARG RUST_TOOLCHAIN=1.92.0
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain ${RUST_TOOLCHAIN}
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /build
COPY Cargo.toml Cargo.lock rust-toolchain.toml pyproject.toml README.md LICENSE NOTICE ./
COPY LICENSES ./LICENSES
COPY crates ./crates
COPY python ./python

RUN pip install --no-cache-dir "maturin>=1.9,<2.0" && \
    maturin build --release --locked --out /wheels

FROM python:3.11-slim AS runtime
WORKDIR /app

RUN groupadd --system --gid 10001 arena && \
    useradd --system --uid 10001 --gid arena --create-home --home-dir /home/arena arena

COPY --from=builder /build/LICENSE /build/NOTICE /app/
COPY --from=builder /build/LICENSES /app/LICENSES
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl "fastapi>=0.110" "uvicorn>=0.35.0" "websockets>=12.0" "httpx>=0.27" && \
    rm -rf /wheels && \
    mkdir -p /data && \
    chown -R arena:arena /app /data

VOLUME ["/data"]
ENV ARENA_HOST="0.0.0.0" \
    ARENA_PORT="8765" \
    ARENA_DATA_DIR="/data" \
    ARENA_MODE="yonma" \
    ARENA_ROUND_MODE="south" \
    ARENA_RULE=""

EXPOSE 8765
USER arena
CMD ["bakkai-arena-server"]
