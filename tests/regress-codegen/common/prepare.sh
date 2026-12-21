#!/usr/bin/env bash
# prepare.sh <run dir> <branch>: clean clone of fullo/annepro2-configurator at the start of the 9/12 run.
# Start = 3a2b865 plus the uncommitted src/keycodes.mjs and src/model.mjs of 420bac6 (as in modalita.md, section 2).
set -euo pipefail
RUN=$1; BR=$2
BASE=3a2b865; FILES_FROM=420bac6
mkdir -p "$RUN"
if [ ! -d "$RUN/repo/.git" ]; then
	git clone -q https://github.com/fullo/annepro2-configurator.git "$RUN/repo"
fi
cd "$RUN/repo"
git checkout -q -B "$BR" "$BASE"
git branch --unset-upstream 2>/dev/null || true
for f in src/keycodes.mjs src/model.mjs; do git show "$FILES_FROM:$f" > "$f"; done
npm install --no-audit --no-fund --silent >/dev/null 2>&1
git status --short
echo "prepared $RUN/repo on $BR from $BASE"
