#!/bin/bash
set -e

case "$1" in
    train)
        echo "Running Training Script..."
        shift
        exec python src/train.py "$@"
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