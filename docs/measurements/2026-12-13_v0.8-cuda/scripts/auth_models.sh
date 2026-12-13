#!/usr/bin/env bash
# Step 3: does Inkpen read the server's profile through the key? Inkpen gives pi the models and context windows taken from
# GET /v1/inkwell/profile (inkpen src/inkwell.ts, modelWindows); without the profile it falls back to its defaults.
# `pi --list-models inkwell` with the key and without it, against serve --api-key --ctx 32768.
. "$(dirname "$0")/common.sh"
O=$D/auth/pi; P=8097; U=http://127.0.0.1:$P; KEY=$(openssl rand -hex 24); red() { sed "s/$KEY/KEY/g"; }
v=$(guard) || exit $?
(cd $R && "$INK" serve --host 0.0.0.0 --port $P --api-key "$KEY" --mode fast --model "$IQ3" --kv q8 --ctx 32768 --kv-cache-gb 0 > "$O/serve_models.raw" 2>&1) &
t=0; until grep -q listening "$O/serve_models.raw"; do sleep 1; t=$((t+1)); [ $t -gt 600 ] && break; done
cd /f/Claude-Data/F--GitHub-Inference/v08cuda/piproj
INKWELL_URL=$U INKWELL_API_KEY=$KEY timeout 120 pi --list-models inkwell < /dev/null 2>&1 | red > "$O/list_models_key.txt"
INKWELL_URL=$U INKWELL_API_KEY= timeout 120 pi --list-models inkwell < /dev/null 2>&1 | red > "$O/list_models_nokey.txt"
curl -s $U/v1/inkwell/profile -H "Authorization: Bearer $KEY" | red > "$O/profile.json"
taskkill //F //IM inkwell.exe >/dev/null 2>&1; sleep 3; red < "$O/serve_models.raw" > "$O/serve_models.log"; rm -f "$O/serve_models.raw"
grep -lr "$KEY" "$O" && echo "KEY LEAKED" || echo "no file contains the key"
