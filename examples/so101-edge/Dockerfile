# syntax=docker/dockerfile:1
#
# Cross-build the static `so101-edge` binary for the Raspberry Pi (Rust 1.98 / edition 2024).
#
# Default target is ARMv6 hard-float static musl (Raspberry Pi Zero W, 32-bit
# Raspberry Pi OS), matching `examples/edge-rust/Dockerfile`:
#
#   docker build --output examples/so101-edge/dist examples/so101-edge
#
# Other boards:
#   --build-arg TARGET=armv7-unknown-linux-musleabihf     (32-bit Pi 2/3/4)
#   --build-arg TARGET=aarch64-unknown-linux-musl         (64-bit Pi OS)
#   --build-arg TARGET=x86_64-unknown-linux-musl          (workstation / CI)
#
# Offline unit tests & local mock container:
#   docker build --target test examples/so101-edge
#   docker build --target runtime -t so101-edge:local examples/so101-edge
#   docker run --rm -p 8082:8082 so101-edge:local serve --mock --allow-no-token --allow-execute

ARG RUST_VERSION=1.98
ARG TARGET=arm-unknown-linux-musleabihf

FROM rust:${RUST_VERSION}-slim-bookworm AS source
RUN apt-get update && apt-get install -y --no-install-recommends \
      git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY .cargo ./.cargo
COPY src ./src

FROM source AS test
RUN cargo test --release --locked

FROM source AS native
RUN cargo build --release --locked

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=native /src/target/release/so101-edge /usr/local/bin/so101-edge
EXPOSE 8082
ENTRYPOINT ["/usr/local/bin/so101-edge"]

FROM source AS cross
ARG TARGET
# musl targets are self-contained: rustc links its bundled libc with rust-lld
# (configured in .cargo/config.toml), and hebbian-so101 uses serialport with
# default-features = false (no libudev), so no cross C toolchain is needed.
RUN rustup target add "${TARGET}" \
    && cargo build --release --target "${TARGET}" --locked

# Final deliverable: a single static executable for the Pi Zero W by default.
FROM scratch AS bin
ARG TARGET
COPY --from=cross /src/target/${TARGET}/release/so101-edge /so101-edge
