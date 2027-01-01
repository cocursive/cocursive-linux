# Minimal Zero-Trust Rootless Container (`FROM scratch` + Static musl + Embedded Mozilla WebPKI)
# Build:
#   docker build -t cocursive-linux:v0.6.0 .
# Run (cgroups v2 CPU & RAM bounded, non-root UID 65532):
#   docker run -d --name cocursive-node --cpus="4.0" --memory="2g" \
#     -v cocursive_state:/data cocursive-linux:v0.6.0 start --headless --enable-inference

FROM rust:1.101-alpine AS builder
RUN apk add --no-cache build-base musl-dev
WORKDIR /workspace
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates

ENV RUSTFLAGS="-C target-feature=+crt-static"
RUN cargo test --workspace --locked && \
    cargo build --release --locked -p cocursive-cli && \
    strip /workspace/target/release/cocursive && \
    mkdir -p /empty_data/config /empty_data/data && \
    chmod 0700 /empty_data /empty_data/config /empty_data/data

FROM scratch
COPY --from=builder /workspace/target/release/cocursive /cocursive
COPY --from=builder --chown=65532:65532 /empty_data /data
ENV COCURSIVE_HOME=/data
ENV NO_COLOR=1
VOLUME ["/data"]
USER 65532:65532
ENTRYPOINT ["/cocursive"]
CMD ["start", "--headless"]
