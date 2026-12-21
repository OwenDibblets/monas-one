#!/bin/bash
# usage: start_mem.sh -> fake upstream (9320), a plain hub (1290) and a hub with the starter memory (1291), fresh data dirs in /tmp/mem_e2e
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
pkill -f "fake_mem_upstream.py 9320"; pkill -f "monas serve --port 129"; sleep 0.5
rm -rf /tmp/mem_e2e; mkdir -p /tmp/mem_e2e; rm -f /tmp/mem_calls.jsonl /tmp/mem_extract.json /tmp/mem_delay
nohup python3 "$HERE/fake_mem_upstream.py" 9320 > /tmp/mem_e2e/up.log 2>&1 &
sleep 1
MONAS_SEED=0 MONAS_HOME=/tmp/mem_e2e/data nohup env PYTHONPATH="$REPO" python3 -m monas serve --port 1290 > /tmp/mem_e2e/hub.log 2>&1 &
MONAS_SEED=1 MONAS_HOME=/tmp/mem_e2e/seeded nohup env PYTHONPATH="$REPO" python3 -m monas serve --port 1291 > /tmp/mem_e2e/hub2.log 2>&1 &
sleep 2.5
for p in 1290 1291; do curl -s -X POST localhost:$p/api/devices -H 'content-type: application/json' -d '{"name":"fake","url":"http://127.0.0.1:9320","kind":"lmstudio"}' > /dev/null; done
curl -s localhost:1290/v1/models; echo
