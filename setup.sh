#!/usr/bin/env bash
# Linux/macOS setup: creates a local virtualenv and installs everything.
set -euo pipefail
cd "$(dirname "$0")"

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
# CPU-only torch keeps the Linux install small; requirements.txt is satisfied by it.
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt

echo "Setup done. Start the Streamlit app with:"
echo "  source .venv/bin/activate && streamlit run app/nn_app.py"
