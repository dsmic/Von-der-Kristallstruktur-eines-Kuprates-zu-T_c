#!/bin/bash
# i9: usage watch_v.sh HOST PORT LOCALDIR [DT=300]. Every DT s copy results from the vast instance (/workspace/ahm) to LOCALDIR/run;
# when the instance is idle (no 'bash next_running.sh', no next.sh, idle20.sh running and idle_since present): final copy, md5 check,
# touch pulled (-> idle20.sh destroys after 20 min idle), exit 0 (caller informs the user). md5 failure -> exit 1 (no pulled -> stop).
H=$1; P=$2; D=$3; DT=${4:-300}; cd $D; mkdir -p run
S="ssh -p $P -o ConnectTimeout=20 root@$H"
get() { rsync -a -e "ssh -p $P -o ConnectTimeout=20" --include='*.json' --include='*.out' --include='*.mpack' --include='*.ckpt' --include='*.log' --include='*.sh' --include='*.pkl' --include='*.npz' --include='*.done' --exclude='*' root@$H:/workspace/ahm/ run/; }
idle() { $S 'cd /workspace/ahm; test -f idle_since && ! test -f next.sh && ! pgrep -f "^bash next_running.sh" >/dev/null && pgrep -f "^bash idle20.sh" >/dev/null' 2>/dev/null; }
until idle; do get; date; sleep $DT; done
for t in 1 2 3; do
  get
  $S 'cd /workspace/ahm; md5sum *.json *.pkl *.out' 2>/dev/null | grep -E "^[0-9a-f]{32} " > run/remote.md5
  (cd run && grep -q "\.json$" remote.md5 && md5sum -c --quiet remote.md5) && { $S 'touch /workspace/ahm/pulled'; echo pulled_ok; exit 0; }
  sleep 30
done
echo md5_failed; exit 1
