#!/usr/bin/env bash
# Round 2 of learning from the search (Yosif's yes, 2026-11-10: the home server and the Mac
# together): copy each machine's saved parts to the other every minute, never overwriting a
# part, until both recorders have stopped; then a last copy both ways and the Mac's summary.
set -uo pipefail
RUN=/Users/yosifelessawi/Projects/estimation-run-expert-2
MAC=$RUN/runs/onenet/expert-2/record/parts
SERVER=home-server:estimation-engine/runs/onenet/expert-2/record/parts
say() { echo "[sync $(date '+%m-%d %H:%M')] $*"; }
copy() {
  rsync -a --ignore-existing --exclude '*.tmp.npz' --include 'part-*.npz' --exclude '*' "$SERVER/" "$MAC/" || say "copy from the server failed"
  rsync -a --ignore-existing --exclude '*.tmp.npz' --include 'part-*.npz' --exclude '*' "$MAC/" "$SERVER/" || say "copy to the server failed"
}
mac_running() { pgrep -f "onenet_record run --config configs/onenet-expert-2.toml" >/dev/null; }
server_running() { ssh -o ConnectTimeout=10 home-server 'pgrep -f "gpu_record run --config configs/onenet-expert-2.toml" >/dev/null'; }
say "started"
while mac_running || server_running; do
  copy
  say "$(ls "$MAC" | grep -c '^part-.*[0-9]\.npz$') of 200 parts on the Mac"
  sleep 60
done
copy
say "both recorders stopped; $(ls "$MAC" | grep -c '^part-.*[0-9]\.npz$') of 200 parts on the Mac"
cd "$RUN" && uv run python -m estimation.rl.onenet_record run --config configs/onenet-expert-2.toml \
  --out runs/onenet/expert-2/record >> runs/onenet/expert-2/record.log 2>&1
say "summary: $(tr -d '\n ' < runs/onenet/expert-2/record/summary.json)"
touch runs/onenet/expert-2/record.done
