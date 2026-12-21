#!/bin/bash
# 18.12.: takeover of job5070.sh: st8 moved to the 3060; after hg1616_st16_rhoa (PID 3146): done marker, then next.sh loop (chunk test queued), destroy after 6 h idle (if pulled).
cd /workspace/ahm
source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr "\0" "\n" < /proc/1/environ | sed -n "s/^$v=//p")"; done
while kill -0 3146 2>/dev/null; do sleep 30; done
echo "done b $(date -u)" >> job.log; date > job5070.done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
n=0
while [ $n -lt 360 ]; do
  if [ -f next.sh ]; then mv next.sh next_running.sh; echo "next.sh $(date -u)" >> job.log; bash next_running.sh > next_running.log 2>&1; mv next_running.sh next_done_$(date +%s).sh; n=0; fi
  sleep 60; n=$((n+1))
done
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
