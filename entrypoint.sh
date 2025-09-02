#!/bin/bash
set -euo pipefail

case "$1" in
  train)
    echo "Running Training Script..."
    shift
    python src/train.py "$@"

    echo "Training complete. Running MLflow logic..."
    exec python src/mlflow_upload.py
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
    exec python src/evaluate.py "$@"
    ;;

  *)
    exec "$@"
    ;;
esac
