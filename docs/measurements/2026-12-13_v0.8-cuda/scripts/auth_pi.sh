#!/usr/bin/env bash
# Step 3, pi part again: in auth.sh pi printed nothing (exit 0). Here the server is first waited for until it prints
# "listening" (model loaded), pi gets stdin from /dev/null (with an open stdin pi -p waits for it: the first try here
# hung 10 minutes and was stopped), and runs also with --mode json so that every event is kept. Key made at run time, never saved.
. "$(dirname "$0")/common.sh"
O=$D/auth/pi; envjson "$O" "pi + Inkpen against serve --api-key"
P=8097; U=http://127.0.0.1:$P; KEY=$(openssl rand -hex 24); red() { sed "s/$KEY/KEY/g"; }
v=$(guard) || exit $?
(cd $R && "$INK" serve --host 0.0.0.0 --port $P --api-key "$KEY" --mode fast --model "$IQ3" --kv q8 --ctx 32768 --kv-cache-gb 0 > "$O/serve.raw" 2>&1) &
t=0; until grep -q listening "$O/serve.raw"; do sleep 1; t=$((t+1)); [ $t -gt 600 ] && break; done; echo "listening after ${t} s" > "$O/start.txt"
W=/f/Claude-Data/F--GitHub-Inference/v08cuda/piproj
cd $W
for run in "task:Read calc.py and tell me in one sentence what bug it has. Do not change the file." "inkpen:/inkpen"; do
    n=${run%%:*}; q=${run#*:}
    INKWELL_URL=$U INKWELL_API_KEY=$KEY timeout 600 pi -p --mode json --model inkwell/inkling-2-mini-fast "$q" < /dev/null 2>&1 | red > "$O/pi_$n.jsonl"; echo "exit ${PIPESTATUS[0]}" >> "$O/pi_$n.exit"
    INKWELL_URL=$U INKWELL_API_KEY=$KEY timeout 600 pi -p --model inkwell/inkling-2-mini-fast "$q" < /dev/null 2>&1 | red > "$O/pi_$n.txt"; echo "exit ${PIPESTATUS[0]}" >> "$O/pi_$n.exit"
done
INKWELL_URL=$U INKWELL_API_KEY= timeout 300 pi -p --model inkwell/inkling-2-mini-fast "/inkpen" < /dev/null 2>&1 | red > "$O/pi_inkpen_nokey.txt"   # without the key, for contrast
curl -s $U/v1/inkwell/telemetry -H "Authorization: Bearer $KEY" | red > "$O/telemetry_after.json"
taskkill //F //IM inkwell.exe >/dev/null 2>&1; sleep 3; red < "$O/serve.raw" > "$O/serve.log"; rm -f "$O/serve.raw"
grep -lr "$KEY" "$O" && echo "KEY LEAKED" || echo "no file contains the key"
