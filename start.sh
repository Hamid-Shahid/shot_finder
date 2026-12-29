#!/usr/bin/env bash
# Starts ShotFinder: database, API, worker and web page. Ctrl+C stops everything
# except the database, which keeps running quietly in Docker.
set -euo pipefail
# Gives each program below its own process group, so stopping one also stops its children.
set -m
cd "$(dirname "$0")"
# The programs below run in the background. If one tried to read the keyboard, Linux would
# pause it, so none of them gets one. Ctrl+C still works.
exec </dev/null

for port in 8100 3100; do
  if ss -ltnH "( sport = :$port )" | grep -q .; then
    echo "Port $port is already in use. Is ShotFinder already running?" >&2
    exit 1
  fi
done

docker compose up -d --wait
(cd backend && uv run python -m app.setup_db)

pids=()
stop() {
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do kill -- "-$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap stop EXIT INT TERM

(cd backend && exec uv run uvicorn app.main:app --host 127.0.0.1 --port 8100) & pids+=($!)
(cd backend && exec uv run python -m app.worker) & pids+=($!)
(cd frontend && exec npm run dev) & pids+=($!)

echo "ShotFinder: http://localhost:3100"
wait -n
