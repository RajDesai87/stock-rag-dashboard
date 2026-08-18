#!/usr/bin/env bash
set -e

python - <<'PY'
from src.data_setup import ensure_processed_feature_data
status = ensure_processed_feature_data()
print(status)
PY

python -m streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0
