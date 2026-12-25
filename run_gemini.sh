#!/bin/bash
# Runs both agents on three Gemini models that Google offers free of charge. Paste the key once.
# It is used for this run only and is not saved. The models run side by side. If a limit stops one,
# it waits 15 minutes and carries on. Finished cases are kept, so you can stop it at any time and
# run the same command later.
#
# Google may use free-tier prompts to improve its products. These agents only send test scores
# from public or made-up data. Never point them at private recordings.
cd "$(dirname "$0")" || exit 1
if [ -z "$GOOGLE_API_KEY" ]; then
  if [ -t 0 ]; then
    read -rs -p "Paste your Gemini API key (nothing will show), then press Return: " GOOGLE_API_KEY; echo
  else                                                         # no terminal: ask in a small window
    GOOGLE_API_KEY=$(osascript -e 'text returned of (display dialog "Paste your Gemini API key for the agent runs. It is used for this run only and is not saved." with title "Gemini run" default answer "" with hidden answer)') || exit 3
  fi
  export GOOGLE_API_KEY
fi
[ -n "$GOOGLE_API_KEY" ] || { echo "No key given."; exit 3; }
command -v caffeinate >/dev/null && (caffeinate -i -w $$ &)    # keep the Mac awake until this ends

JOBS=("open_agent.py --cases 40" "brain_agent.py --cases 20" "agent.py --cases 20 --checks 4")
[ $# -gt 0 ] && JOBS=("$@")                                    # or name the jobs: ./run_gemini.sh "open_agent.py --cases 40"

one_model() {
  export MODEL=$1
  for job in "${JOBS[@]}"; do
    for try in $(seq 288); do
      ./.venv/bin/python $job; code=$?
      [ $code -ne 1 ] && break
      echo "waiting 15 minutes, then carrying on ($(date +%H:%M))"; sleep 900
    done
    [ $code -eq 2 ] && echo "skipped" && return
  done
  echo "finished"
}

for m in ${MODELS:-gemini-4-hydrogen gemini-3.8-flash gemini-3.5-flash-lite}; do
  for w in $(seq 0 $((${WORKERS:-1} - 1))); do                 # WORKERS=4 splits the tables of open_agent.py over four workers
    SHARE="$w/${WORKERS:-1}" one_model "$m" 2>&1 | sed -l "s/^/[$m] /" &
  done
done
wait
echo "ALL DONE"
