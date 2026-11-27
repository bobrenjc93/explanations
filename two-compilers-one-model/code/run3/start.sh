#!/bin/bash
# start.sh: marks the start of the third climb: writes start_time and both sides' deadlines (three hours from now).
# Run it at the moment the two agents are launched (prompts: prompt_tc.txt, prompt_vm.txt), once.
H=/home/dev/local/hill3
if [ -e $H/start_time ]; then echo "start.sh: already started at $(date -u -d @$(cat $H/start_time) +%FT%TZ)"; exit 1; fi
for side in tc vm; do
  [ -s $H/$side/log.jsonl ] || { echo "start.sh: $side has no starting row yet (measure $side --official 'start: the dashboard's configuration')"; exit 1; }
done
NOW=$(date +%s)
echo $NOW > $H/start_time
echo $((NOW + 10800)) > $H/tc/deadline
echo $((NOW + 10800)) > $H/vm/deadline
echo "started $(date -u -d @$NOW +%FT%TZ); deadline $(date -u -d @$((NOW + 10800)) +%FT%TZ)"
echo "then write $H/agents.json: {\"tc\": \"<agent id>\", \"vm\": \"<agent id>\"} (or launch the agents with the descriptions in tools/tokens.py)"
