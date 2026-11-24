#!/usr/bin/env bash
# Bring up the board systems for the bake-off, and make them reachable from the GPU reference box.
#
# Topology (the ports are NOT interchangeable -- :8088/:8089 speak JSON-lines, not OpenAI):
#
#   roma:      lfm3_v2 --daemon 8088  +  lfm2_moe --daemon 8089     raw NPU engines
#   dev host:  lfm3_openai_server.py --port 8000 --backend-host roma  OpenAI gateway
#   dev -> gpu: ssh -R 127.0.0.1:8000:127.0.0.1:8000                 gateway on GPU loopback
#
# Why this shape:
#   * The gateway cannot run on roma -- the board has pydantic 1.10 and the server uses v2
#     `ConfigDict`. It runs on the dev host, which has the board SSH access it needs.
#   * The GPU box has no route to the dev host and no SSH trust to roma, but the dev host has
#     trust to both. So the dev host pushes a reverse tunnel to the GPU box. No new LAN exposure:
#     every bind is loopback.
#
# Run from the dev host. Idempotent. Teardown: ./start_board_gateway.sh --stop
set -euo pipefail

GPU_BOX="${GPU_BOX:-inukai@192.168.1.157}"
BOARD="${BOARD:-roma}"
PORT="${PORT:-8000}"
VENV_PY="${VENV_PY:-/home/chri/aixigua/venv/bin/python}"
SERVER_DIR="${SERVER_DIR:-/home/chri/aixigua/romanaccio/src/LFM3}"
LOGDIR="${LOGDIR:-/tmp/bakeoff_gateway}"

if [ "${1:-}" = "--stop" ]; then
    # Bracket the first character so the pattern cannot match this script's own command line:
    # pkill -f matches the wrapping `bash -c` string, which would otherwise kill the caller.
    pkill -f "[s]sh -f -N .*-R 127.0.0.1:$PORT.*$GPU_BOX" || true
    pkill -f "[l]fm3_openai_server.py --host 127.0.0.1 --port $PORT" || true
    echo "stopped tunnel and gateway (board engines left running)"
    exit 0
fi

mkdir -p "$LOGDIR"

echo "== board engines =="
ssh "$BOARD" "ss -ltn | grep -E ':(8088|8089) '" || {
    echo "engines not listening. Start them on $BOARD:" >&2
    echo "  cd /home/chri/models/LFM3-1.7B_TP2       && sudo ./lfm3_v2 --int8 --tp2 --daemon 8088" >&2
    echo "  cd /home/chri/models/LFM2.5-8B-A1B_ENNP  && sudo ./lfm2_moe --daemon 8089" >&2
    exit 1
}

echo "== gateway on dev host =="
if ! curl -sf -m 5 "http://127.0.0.1:$PORT/healthz" >/dev/null; then
    ( cd "$SERVER_DIR" && nohup "$VENV_PY" lfm3_openai_server.py \
        --host 127.0.0.1 --port "$PORT" --backend-host "$BOARD" \
        --backend-port 8088 --moe-port 8089 > "$LOGDIR/gateway.log" 2>&1 < /dev/null & )
    for _ in $(seq 30); do
        curl -sf -m 5 "http://127.0.0.1:$PORT/healthz" >/dev/null && break
        sleep 1
    done
fi
curl -sf -m 5 "http://127.0.0.1:$PORT/healthz" >/dev/null || {
    echo "gateway failed to start; see $LOGDIR/gateway.log" >&2; exit 1; }
echo "  healthz OK"

echo "== dev -> GPU box reverse tunnel =="
# -f forks after auth; plain `nohup ... &` keeps the parent's stdout open and hangs the caller.
if ! ssh "$GPU_BOX" "ss -ltn 2>/dev/null | grep -q '127.0.0.1:$PORT '"; then
    ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
        -R "127.0.0.1:$PORT:127.0.0.1:$PORT" "$GPU_BOX" > "$LOGDIR/tunnel.log" 2>&1 < /dev/null
    sleep 2
fi
ssh "$GPU_BOX" "ss -ltn 2>/dev/null | grep -q '127.0.0.1:$PORT '" || {
    echo "tunnel failed; see $LOGDIR/tunnel.log" >&2; exit 1; }
echo "  GPU loopback:$PORT open"

echo "== end-to-end check from the GPU box =="
ssh "$GPU_BOX" "curl -sf -m 10 http://127.0.0.1:$PORT/v1/models" | head -c 400
echo
echo "ready: board systems reachable at http://127.0.0.1:$PORT on $GPU_BOX"
