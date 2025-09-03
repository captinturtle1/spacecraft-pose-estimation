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

  unit_test)
    echo "Running Unit Tests..."
    shift
    exec pytest tests/unit/ "$@"
    ;;

  integration_test)
    echo "Running Integration Tests..."
    shift
    exec pytest tests/integration/ "$@"
    ;;

  eval)
    echo "Running Evaluation Script..."
    shift
    exec python -m src.evaluate "$@"
    ;;

  *)
    exec "$@"
    ;;
esac
