#!/bin/sh

set -eu

ollama serve &
OLLAMA_PID=$!

cleanup() {
    kill "$OLLAMA_PID" 2>/dev/null || true
    wait "$OLLAMA_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

ATTEMPT=0
until ollama list >/dev/null 2>&1; do
    if ! kill -0 "$OLLAMA_PID" 2>/dev/null; then
        echo "Ollama server exited before becoming ready" >&2
        exit 1
    fi

    ATTEMPT=$((ATTEMPT + 1))
    if [ "$ATTEMPT" -ge 60 ]; then
        echo "Ollama server did not start" >&2
        exit 1
    fi
    sleep 1
done

ollama pull qwen3-embedding:0.6b
ollama pull qwen3:4b
ollama list

exec python3 -m uvicorn src.inferencing.api:app --host 0.0.0.0 --port 8000
