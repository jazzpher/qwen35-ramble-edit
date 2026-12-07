#!/bin/bash
# start_server.sh <gguf> <port> [ctx] [extra llama-server args...]
#   e.g. start_server.sh work/base-q8.gguf 8080 65536 --reasoning-budget 2048
# Kills only the server previously started on this port (pid file), not every llama-server on the
# box -- several arms run side by side.
GG="$1"; PORT="${2:-8080}"; CTX="${3:-65536}"
shift 3 2>/dev/null || shift $#
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
PIDF="/tmp/server_$PORT.pid"
if [ -f "$PIDF" ]; then kill "$(cat "$PIDF")" 2>/dev/null; sleep 2; fi
cd "$LLAMA_DIR" || { echo "no llama.cpp at $LLAMA_DIR (set LLAMA_DIR)"; exit 1; }
nohup ./build/bin/llama-server -m "$GG" -t 4 -c "$CTX" -np 4 --jinja --port "$PORT" "$@" \
    > "/tmp/server_$PORT.log" 2>&1 &
echo $! > "$PIDF"
for i in $(seq 90); do
  s=$(curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null)
  if [ "$s" = '{"status":"ok"}' ]; then echo "up on $PORT"; exit 0; fi
  sleep 1
done
echo "FAILED"; tail -5 "/tmp/server_$PORT.log"; exit 1
