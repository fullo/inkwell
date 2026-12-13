#!/usr/bin/env bash
# Step 3: the API key of a server that listens on the network, checked with curl, then pi + Inkpen against it.
# The key is made at run time (openssl rand -hex 24) and is never written to a file: every output here has it replaced
# by KEY. usage: auth.sh
. "$(dirname "$0")/common.sh"
O=$D/auth; envjson "$O" "serve --host 0.0.0.0 --api-key, curl and Inkpen"
P=8097; U=http://127.0.0.1:$P
LAN=$(ipconfig | grep -a 'IPv4' | grep -o '192\.168\.68\.[0-9]*' | head -1)   # the Wi-Fi/Ethernet address of this PC
KEY=$(openssl rand -hex 24)
red() { sed "s/$KEY/KEY/g"; }
start() {  # label serve-args...
    local n=$1; shift; v=$(guard) || exit $?
    echo "cmd: inkwell serve $* (key replaced) vram_before_mib=$v" | red > "$O/$n.cmd"
    (cd $R && "$INK" serve "$@" 2>&1 | red > "$O/$n.log") &
    t=0; until curl -s -o /dev/null "$U/"; do sleep 1; t=$((t+1)); [ $t -gt 900 ] && { echo "NOT STARTED" >> "$O/$n.cmd"; return 1; }; done
    echo "answering after ${t} s" >> "$O/$n.cmd"
}
stop() { taskkill //F //IM inkwell.exe >/dev/null 2>&1; sleep 5; }
code() {  # label url curl-args...: prints "label: HTTP code"
    local l=$1 u=$2; shift 2
    echo "$l: $(curl -s -o /dev/null -w '%{http_code}' "$@" "$u")" | red | tee -a "$O/curl.txt"
}
: > "$O/curl.txt"
echo "# 1. --host 0.0.0.0 --api-key KEY (port $P); LAN address of this PC: $LAN" | tee -a "$O/curl.txt"
start key --host 0.0.0.0 --port $P --api-key "$KEY" --mode fast --model "$IQ3" --kv q8 --ctx 32768 --kv-cache-gb 0 || exit 1
for p in /v1/models /v1/inkwell/telemetry; do
    code "no key            $p" $U$p
    code "wrong key         $p" $U$p -H "Authorization: Bearer 0000$KEY"
    code "Bearer KEY        $p" $U$p -H "Authorization: Bearer $KEY"
    code "x-api-key KEY     $p" $U$p -H "x-api-key: $KEY"
    code "Bearer KEY + Origin https://evil.example $p" $U$p -H "Authorization: Bearer $KEY" -H "Origin: https://evil.example"
    code "no key, via LAN $LAN $p" http://$LAN:$P$p
    code "Bearer KEY, via LAN $LAN $p" http://$LAN:$P$p -H "Authorization: Bearer $KEY"
done
code "POST chat, no key /v1/chat/completions" $U/v1/chat/completions -H 'content-type: application/json' -d '{"model":"inkling-2-mini-fast","messages":[{"role":"user","content":"hi"}],"max_tokens":4}'
code "POST chat, Origin evil + key /v1/chat/completions" $U/v1/chat/completions -H 'content-type: application/json' -H "Authorization: Bearer $KEY" -H "Origin: https://evil.example" -d '{"model":"inkling-2-mini-fast","messages":[{"role":"user","content":"hi"}],"max_tokens":4}'
for p in / /console; do code "page, no key $p" $U$p; done
curl -s $U/console | head -c 300 | red > "$O/console_head.html"
grep -c '<html\|<!DOCTYPE' "$O/console_head.html" | sed 's/^/console page starts with html markup: /' | tee -a "$O/curl.txt"
curl -s $U/v1/inkwell/profile -H "Authorization: Bearer $KEY" | red > "$O/profile.json"
# pi with Inkpen (F:\GitHub\inkpen at main, a package of pi) pointed at this server with the key
PJ='F:\Claude-Data\F--GitHub-Inference\v08cuda\piproj'; mkdir -p /f/Claude-Data/F--GitHub-Inference/v08cuda/piproj
printf 'def add(a, b):\n    return a - b\n' > /f/Claude-Data/F--GitHub-Inference/v08cuda/piproj/calc.py
git -C /f/GitHub/inkpen log --oneline -1 > "$O/inkpen-commit.txt"
(cd /f/Claude-Data/F--GitHub-Inference/v08cuda/piproj && INKWELL_URL=$U INKWELL_API_KEY=$KEY timeout 600 pi -p --model inkwell/inkling-2-mini-fast \
    "Read calc.py and tell me in one sentence what bug it has. Do not change the file." 2>&1 | red > "$O/pi_task.txt"); echo "pi exit $?" >> "$O/pi_task.txt"
(cd /f/Claude-Data/F--GitHub-Inference/v08cuda/piproj && INKWELL_URL=$U INKWELL_API_KEY=$KEY timeout 300 pi -p --model inkwell/inkling-2-mini-fast "/inkpen" 2>&1 | red > "$O/pi_inkpen.txt"); echo "pi exit $?" >> "$O/pi_inkpen.txt"
# the same without the key: what Inkpen does when the server refuses it
(cd /f/Claude-Data/F--GitHub-Inference/v08cuda/piproj && INKWELL_URL=$U INKWELL_API_KEY= timeout 300 pi -p --model inkwell/inkling-2-mini-fast "/inkpen" 2>&1 | red > "$O/pi_inkpen_nokey.txt"); echo "pi exit $?" >> "$O/pi_inkpen_nokey.txt"
stop
echo "# 2. the same with --local-no-key" | tee -a "$O/curl.txt"
start localnokey --host 0.0.0.0 --port $P --api-key "$KEY" --local-no-key --mode fast --model "$IQ3" --kv q8 --ctx 32768 --kv-cache-gb 0 || exit 1
for p in /v1/models /v1/inkwell/telemetry; do
    code "local-no-key, no key, 127.0.0.1 $p" $U$p
    code "local-no-key, no key, via LAN $LAN $p" http://$LAN:$P$p
    code "local-no-key, no key, X-Forwarded-For $p" $U$p -H "X-Forwarded-For: 203.0.113.7"
    code "local-no-key, Bearer KEY, via LAN $p" http://$LAN:$P$p -H "Authorization: Bearer $KEY"
done
stop
echo "# 3. without --api-key on 0.0.0.0: must refuse to start" | tee -a "$O/curl.txt"
(cd $R && INKWELL_API_KEY= timeout 60 "$INK" serve --host 0.0.0.0 --port $P --mode fast --model "$IQ3" > "$O/nokey_start.log" 2>&1; echo "exit $?" >> "$O/nokey_start.log")
tail -3 "$O/nokey_start.log" | tee -a "$O/curl.txt"
grep -c "$KEY" "$O"/* | grep -v ':0' && echo "KEY LEAKED" || echo "no file contains the key" | tee -a "$O/curl.txt"
