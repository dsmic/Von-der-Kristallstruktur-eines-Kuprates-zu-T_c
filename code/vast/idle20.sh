#!/bin/bash
# vast idle loop (user rule 18.12.): run queued next.sh files (each must 'rm -f pulled' first); after 20 min without work destroy (if pulled,
# set by the local md5-checked sync data/nqs/watch_v.sh) or stop. Waits first for an orphaned 'bash next_running.sh' (takeover case).
cd /workspace/ahm
source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
while pgrep -f "^bash next_running.sh" > /dev/null; do sleep 30; done
[ -f next_running.sh ] && mv next_running.sh next_done_$(date +%s).sh
n=0
while [ $n -lt 20 ]; do
  if [ -f next.sh ]; then mv next.sh next_running.sh; echo "next.sh $(date -u)" >> job.log; bash next_running.sh > next_running.log 2>&1; mv next_running.sh next_done_$(date +%s).sh; n=0; fi
  [ $n -eq 0 ] && date > idle_since
  sleep 60; n=$((n+1))
done
echo "idle 20 min -> destroy/stop $(date -u)" >> job.log
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
