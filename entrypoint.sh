#!/bin/bash
set -e

# This script acts as a router for the container's commands.
# The first argument ($1) determines which process to run.

case "$1" in
    train)
        echo "Running Training Script..."
        # Shift removes the first argument ($1), so the rest can be passed to the script.
        shift
        exec python src/train.py "$@"
        ;;
    predict)
        echo "Starting Prediction API Server..."
        exec uvicorn src.predict:app --host 0.0.0.0 --port 8000
        ;;
    unit_test)
        echo "Running Unit Tests..."
        # You can add pytest-specific flags here if needed
        shift
        exec pytest tests/unit/ "$@"
        ;;
    integration_test)
        echo "Running Integration Tests..."
        # You can add pytest-specific flags here if needed
        shift
        exec pytest tests/integration/ "$@"
        ;;
    eval)
        echo "Running Evaluation Script..."
        shift
        exec python src/evaluate.py "$@"
        ;;
    *)
        # If no command or an unknown command is given, execute whatever was passed.
        # This is useful for debugging, e.g., `docker run my-image bash`.
        exec "$@"
        ;;
esac