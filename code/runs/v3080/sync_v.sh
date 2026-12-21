#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # project root (from the script location)
# i9: usage sync_v.sh HOST PORT LOCALDIR DONEFILE. Every 20 min copy results + checkpoints from the vast 3080 Ti to $D/; after $DONE
# final copy, md5 check of all json/mpack/ckpt/out, then 'pulled' (-> the instance destroys itself).
H=$1; P=$2; D=$3; DONE=$4; DT=${5:-1200}; cd $ROOT/data/nqs/v3080; mkdir -p $D
S="ssh -p $P -o ConnectTimeout=20 root@$H"
get() { rsync -a -e "ssh -p $P -o ConnectTimeout=20" --include='*.json' --include='*.out' --include='*.mpack' --include='*.ckpt' --include='*.log' --include='*.sh' --include='*.pkl' --include='*.npz' --include='proxy.txt' --exclude='*' root@$H:/workspace/ahm/ $D/; }
until $S "test -f /workspace/ahm/$DONE" 2>/dev/null; do get; date; sleep $DT; done
for t in 1 2 3; do
  get
  $S 'cd /workspace/ahm; md5sum *.json *.mpack *.pkl *.out' 2>/dev/null | grep -E "^[0-9a-f]{32} " > $D/remote.md5
  (cd $D && grep -q "\.json$" remote.md5 && md5sum -c --quiet remote.md5) && { $S 'touch /workspace/ahm/pulled'; echo pulled_ok; exit 0; }
  sleep 60
done
echo md5_failed
