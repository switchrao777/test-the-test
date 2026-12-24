#!/bin/bash
# Runs both agents on Gemini, 20 cases each, three ways. The key is used for this run only and is not saved.
# If a daily limit stops it, run the same command again later and it carries on.
cd "$(dirname "$0")" || exit 1
if [ -z "$GOOGLE_API_KEY" ]; then
  read -rs -p "Paste your Gemini API key (nothing will show), then press Return: " GOOGLE_API_KEY; echo; export GOOGLE_API_KEY
fi
./.venv/bin/python brain_agent.py --cases 20 && ./.venv/bin/python agent.py --cases 20 --checks 4
