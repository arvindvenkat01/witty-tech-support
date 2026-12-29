#!/bin/zsh
# Double-click to open the review page.
cd "$(dirname "$0")"
PY=$(command -v python3 || echo "$HOME/anaconda3/bin/python3")
"$PY" src/review_server.py
