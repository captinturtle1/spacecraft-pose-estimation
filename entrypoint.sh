#!/bin/bash
set -euo pipefail

case "$1" in
  train)
    echo "Running Training Script..."
    shift
    exec python -m src.train "$@"
    ;;

  predict)
    echo "Starting Prediction API Server..."
    exec uvicorn src.predict:app --host 0.0.0.0 --port 8000
    ;;

  *)
    exec "$@"
    ;;
esac
