#!/bin/bash
# Runs both agents on two Gemini models, 20 cases each, three ways. Paste the key once.
# It is used for this run only and is not saved. If a rate limit stops a run, this waits
# 15 minutes and carries on, for up to 12 hours. Finished cases are kept if you stop it.
cd "$(dirname "$0")" || exit 1
if [ -z "$GOOGLE_API_KEY" ]; then
  read -rs -p "Paste your Gemini API key (nothing will show), then press Return: " GOOGLE_API_KEY; echo; export GOOGLE_API_KEY
fi
command -v caffeinate >/dev/null && caffeinate -i -w $$ &      # keep the Mac awake until this ends
for MODEL in ${MODELS:-gemini-flash-latest gemini-flash-lite-latest}; do
  export MODEL
  for job in "brain_agent.py --cases 20" "agent.py --cases 20 --checks 4"; do
    echo; echo "=== $MODEL: $job"
    for try in $(seq 48); do
      ./.venv/bin/python $job; code=$?
      [ $code -ne 1 ] && break
      echo "Waiting 15 minutes, then carrying on ($(date +%H:%M))."; sleep 900
    done
    [ $code -eq 2 ] && echo "Skipping $MODEL." && break
  done
done
echo; echo "ALL DONE"
