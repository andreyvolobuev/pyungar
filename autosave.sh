#!/bin/bash
# Auto-save loop for the GPU generation boxes.
#
# Every 60s: stage any NEW settled raw-sample chunks, commit, and push to
# origin/master so generated data is preserved off-box continuously.
#
#   nohup bash autosave.sh > autosave.log 2>&1 </dev/null & echo $! > autosave.pid
#
# Notes:
#   - Only ever `git add`s data/train_samples/*.raw.pt — never code. So a
#     box's local code edits / logs are never committed by accident.
#   - `-mmin +1` skips files modified in the last minute, avoiding committing a
#     chunk that is still being written (torch.save is not atomic).
#   - `pull --rebase --autostash` keeps multiple boxes + the laptop in sync
#     (each box commits a disjoint prefix: s1, s2, ... so no content conflicts).
cd "$(dirname "$0")" || exit 1
# Primary sync remote: "backup" (bare repo on box3) while the GitHub origin
# is over its size quota and rejects pushes. Origin push stays best-effort so
# history resumes flowing to GitHub automatically once the quota is fixed.
SYNC_REMOTE=$(git remote | grep -qx backup && echo backup || echo origin)
while true; do
  find data/train_samples \( -name "*.raw.pt" -o -name "aux_*.pt" \) -mmin +1 -print0 2>/dev/null | xargs -0 -r git add 2>/dev/null
  if ! git diff --cached --quiet 2>/dev/null; then
    git commit -m "generated more data (cloud, gpu)" >/dev/null 2>&1
    git pull --rebase --autostash "$SYNC_REMOTE" master >/dev/null 2>&1
    if git push "$SYNC_REMOTE" master >/dev/null 2>&1; then
      echo "$(date +%H:%M:%S) PUSHED->$SYNC_REMOTE $(git log -1 --format=%h)"
    else
      echo "$(date +%H:%M:%S) push FAILED (committed locally), retry next loop"
    fi
    [ "$SYNC_REMOTE" = backup ] && git push origin master >/dev/null 2>&1
  fi
  sleep 60
done
