#!/bin/bash
# srv.sh <gguf> <port> [ctx]
GG="$1"; PORT="${2:-8080}"; CTX="${3:-65536}"
pkill -x llama-server 2>/dev/null; sleep 2
cd /root/llama.cpp
nohup ./build/bin/llama-server -m "$GG" -t 4 -c "$CTX" -np 4 --jinja --port "$PORT" > /tmp/server_$PORT.log 2>&1 &
for i in $(seq 60); do
  s=$(curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null)
  if [ "$s" = '{"status":"ok"}' ]; then echo "up on $PORT"; exit 0; fi
  sleep 1
done
echo "FAILED"; tail -5 /tmp/server_$PORT.log; exit 1
