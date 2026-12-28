FROM docker.io/library/rust:1.101-slim-bookworm AS builder
WORKDIR /src
COPY . .
RUN cargo build --release --locked -p oktin-daemon -p oktin-edge -p oktin-ffi

FROM docker.io/library/debian:bookworm-slim
RUN useradd -m -u 1000 oktin
COPY --from=builder /src/target/release/oktin /usr/local/bin/oktin
COPY --from=builder /src/target/release/oktin-edge /usr/local/bin/oktin-edge
USER oktin
ENTRYPOINT ["/usr/local/bin/oktin"]
