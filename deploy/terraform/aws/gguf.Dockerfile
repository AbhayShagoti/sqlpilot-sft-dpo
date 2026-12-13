FROM ghcr.io/ggml-org/llama.cpp:server
COPY --from=weights /model.gguf /models/model.gguf
