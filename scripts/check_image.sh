#!/usr/bin/env bash
set -euo pipefail

IMAGE="$1"
MAX_MB="${MAX_IMAGE_MB:-500}"
NAME="image-check-$$"

MB=$(($(docker image inspect "$IMAGE" --format='{{.Size}}') / 1024 / 1024))
echo "размер образа: ${MB} МБ"
[ "$MB" -lt "$MAX_MB" ] || { echo "образ вырос больше ${MAX_MB} МБ"; exit 1; }

[ "$(docker run --rm "$IMAGE" whoami)" = "appuser" ] || { echo "контейнер работает не от appuser"; exit 1; }

docker run -d --name "$NAME" -e MLFLOW_TRACKING_URI=http://localhost:9 "$IMAGE" >/dev/null
trap 'docker logs "$NAME"; docker rm -f "$NAME" >/dev/null' EXIT

ask() {
  docker exec -i "$NAME" python - "$@" <<'PY'
import json
import sys

import httpx

base = "http://localhost:8000"
health = httpx.get(f"{base}/health").json()
assert health["model_loaded"], health
example = httpx.get(f"{base}/openapi.json").json()["components"]["schemas"]["Customer"]["example"]
answer = httpx.post(f"{base}/predict", json=example)
answer.raise_for_status()
print(json.dumps(answer.json()))
PY
}

for _ in $(seq 1 30); do
  if ask 2>/dev/null; then
    echo "образ отвечает"
    exit 0
  fi
  sleep 2
done
ask
