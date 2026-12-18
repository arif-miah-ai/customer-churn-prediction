#!/usr/bin/env bash
set -euo pipefail

echo "Installing API dependencies..."
python -m pip install -r requirements-api.txt

echo "Creating models directory..."
mkdir -p models

echo "Downloading CatBoost model..."
curl --fail --location --retry 3 \
    "https://github.com/arif-miah-ai/customer-churn-prediction/releases/download/v1.0.0/churn_model.joblib" \
    --output models/churn_model.joblib

echo "Verifying model integrity..."
echo "e669a3f93afde98af75587bae58a88915edfc7deb1a3afc05d026800f69cc0f4  models/churn_model.joblib" | sha256sum -c -

echo "Testing model inference..."
python smoke_test.py

echo "Build completed successfully!"