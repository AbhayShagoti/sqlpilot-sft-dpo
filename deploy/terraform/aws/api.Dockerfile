FROM sqlpilot-demo:local
COPY --from=tokenizer / /models/tokenizer
