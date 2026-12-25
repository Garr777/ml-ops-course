#!/usr/bin/env bash
set -euo pipefail
python -m src.data.generate --n "${CI_ROWS:-4000}"
python -m src.data.prepare
python -m src.train --no-mlflow
python -m src.evaluate
