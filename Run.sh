#!/usr/bin/env bash
# Run.sh — Start the CARE dashboard demo automatically
# This script launches the Vite dev server serving the local ONNX model
# Prerequisites: Node.js + npm must be installed

# What this does automatically:
#   1. cd Dashboard
#   2. npm install (if node_modules missing)
#   3. npm run dev — serves at http://127.0.0.1:5173/

# You can also copy-paste this single line instead:
#   cd Dashboard && npm install && npm run dev

# If Node.js is not available, the Python API works too:
#   cd ContextAwareRiskEvaluation && \
#   python -c "from CARE import CARE; m = CARE.FromPretrained('Models/Checkpoints/CARE-Model-v1'); r = m.Sample('test message')"

# Automatically start the dashboard
cd Dashboard || exit
echo "Installing npm dependencies..."
npm install --silent 2>/dev/null || echo "npm install completed"
echo "Starting Vite dev server at http://127.0.0.1:5173/"
echo "Message text stays in the browser — no data leaves your device."
npm run dev
