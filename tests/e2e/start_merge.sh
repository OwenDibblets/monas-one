#!/bin/bash
# usage: start_merge.sh  -> fake upstream (9312) + hub from this repo (1280), fresh data dir in /tmp/merge2_e2e
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
pkill -f "fake_merge_upstream.py 9312"; pkill -f "monas serve --port 1280"; sleep 0.5
rm -rf /tmp/merge2_e2e; mkdir -p /tmp/merge2_e2e; rm -f /tmp/merge2_calls.jsonl /tmp/merge2_fail
nohup python3 "$HERE/fake_merge_upstream.py" 9312 > /tmp/merge2_e2e/up.log 2>&1 &
sleep 1
MONAS_SEED=0 MONAS_HOME=/tmp/merge2_e2e/data nohup env PYTHONPATH="$REPO" python3 -m monas serve --port 1280 > /tmp/merge2_e2e/hub.log 2>&1 &
sleep 2
curl -s -X POST localhost:1280/api/devices -H 'content-type: application/json' -d '{"name":"fake","url":"http://127.0.0.1:9312","kind":"lmstudio"}' ; echo
curl -s localhost:1280/v1/models; echo
