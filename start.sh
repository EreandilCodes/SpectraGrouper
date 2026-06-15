#!/usr/bin/env bash
# start.sh - Launch the Spectral Data Merger Dash app

set -euo pipefail

VENV_DIR=".venv"

echo "===================================="
echo "Spectral Data Merger - Startup"
echo "===================================="

# Create virtual environment if it doesn't exist
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

# Activate virtual environment
source "$VENV_DIR/bin/activate"

# Install or upgrade dependencies
echo "Installing dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

# Run the application
echo "Starting Dash app on http://0.0.0.0:8050"
echo "Press Ctrl+C to stop."
python app.py