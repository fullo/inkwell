#!/usr/bin/env bash
# Step 3, the Inkpen part again. In auth_pi.sh Git Bash rewrote the argument "/inkpen" into "C:/Program Files/Git/inkpen"
# (MSYS path conversion), so pi got a path as the prompt, the model went looking for it and the run hit the 600 s
# timeout (raw/auth/pi/pi_inkpen.*, kept). Here MSYS_NO_PATHCONV=1 keeps the argument as written. Key made at run time, never saved.
. "$(dirname "$0")/common.sh"
export MSYS_NO_PATHCONV=1
O=$D/auth/pi2; envjson "$O" "pi + Inkpen /inkpen against serve --api-key, no path conversion"
P=8097; U=http://127.0.0.1:$P; KEY=$(openssl rand -hex 24); red() { sed "s/$KEY/KEY/g"; }
v=$(guard) || exit $?
(cd $R && "$INK" serve --host 0.0.0.0 --port $P --api-key "$KEY" --mode fast --model "$IQ3" --kv q8 --ctx 32768 --kv-cache-gb 0 > "$O/serve.raw" 2>&1) &
t=0; until grep -q listening "$O/serve.raw"; do sleep 1; t=$((t+1)); [ $t -gt 600 ] && break; done; echo "listening after ${t} s" > "$O/start.txt"
cd /f/Claude-Data/F--GitHub-Inference/v08cuda/piproj
INKWELL_URL=$U INKWELL_API_KEY=$KEY timeout 300 pi -p --mode json --model inkwell/inkling-2-mini-fast "/inkpen" < /dev/null 2>&1 | red > "$O/pi_inkpen.jsonl"; echo "exit ${PIPESTATUS[0]}" >> "$O/pi_inkpen.exit"
INKWELL_URL=$U INKWELL_API_KEY=$KEY timeout 300 pi -p --model inkwell/inkling-2-mini-fast "/inkpen" < /dev/null 2>&1 | red > "$O/pi_inkpen.txt"; echo "exit ${PIPESTATUS[0]}" >> "$O/pi_inkpen.exit"
INKWELL_URL=$U INKWELL_API_KEY= timeout 300 pi -p --model inkwell/inkling-2-mini-fast "/inkpen" < /dev/null 2>&1 | red > "$O/pi_inkpen_nokey.txt"; echo "exit ${PIPESTATUS[0]}" >> "$O/pi_inkpen.exit"
curl -s $U/v1/inkwell/telemetry -H "Authorization: Bearer $KEY" | red > "$O/telemetry_after.json"
taskkill //F //IM inkwell.exe >/dev/null 2>&1; sleep 3; red < "$O/serve.raw" > "$O/serve.log"; rm -f "$O/serve.raw"
grep -lr "$KEY" "$O" && echo "KEY LEAKED" || echo "no file contains the key"
