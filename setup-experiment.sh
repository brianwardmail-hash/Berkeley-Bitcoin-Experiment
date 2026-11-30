#!/usr/bin/env bash
# Isolated environment for the Berkeley Indicator experiment only.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  'tensorflow==2.15.1' 'numpy==1.26.4' 'pandas==1.5.3' \
  'scikit-learn==1.4.2' 'ta==0.11.0' 'plotly==5.24.1' \
  'requests==2.32.5' 'jupyterlab==4.2.7' 'ipywidgets==8.1.5'
.venv/bin/python -c 'import tensorflow as tf, pandas, numpy, sklearn, ta, requests, plotly; print("Python environment ready. TensorFlow:", tf.__version__)'
echo "Setup complete. Activate with: source .venv/bin/activate"
echo "Original predictor still requires legacy import/API compatibility fixes before running."
