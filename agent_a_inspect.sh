#!/usr/bin/env bash
# agent_a_inspect.sh - READ-ONLY inspection of the Scratch RSI project, the overnight controller and any LLM wiring.
# It changes nothing in the project, starts nothing, stops nothing. Its only output file is a text report in
# /root/scratch_rsi_inspection/ (outside the project). Run:  bash agent_a_inspect.sh   then paste the report back.
set -u
OUT=/root/scratch_rsi_inspection; mkdir -p "$OUT"; TS=$(date +%Y%m%d_%H%M%S); R="$OUT/report_$TS.txt"
P=/root/Scratch-rsi; E=$P/agent_a_evo12; O=$E/overnight_20261129; PID=408194
EXPECT=ca8e963a45e5d72427d6ec1840b688f22ef3c1c7e37d83f2f494b83a461530d7
{
echo "=== 0. time / host"; date; uptime; nproc; free -h | head -2; df -h / | tail -1
echo; echo "=== 1. OVERNIGHT CONTROLLER (PID $PID) - has it finished?"
if ps -p $PID >/dev/null 2>&1; then echo "STILL RUNNING:"; ps -o pid,etime,%cpu,%mem,args -p $PID; else echo "NOT RUNNING (finished, crashed or stopped)"; fi
echo "-- any process that looks like a controller/evolver (do NOT start another one while this lists something):"
pgrep -af "agent_a_evo12|overnight|rsi_" | grep -v -E "pgrep|agent_a_inspect" || echo "(none)"
echo; echo "=== 2. overnight output folder"
ls -la --time-style=long-iso "$O" 2>/dev/null | head -60 || echo "folder not found: $O"
echo "-- number of entries: $(ls "$O" 2>/dev/null | wc -l)   newest 8:"; ls -t "$O" 2>/dev/null | head -8
for f in $(ls -t "$O"/*.log "$O"/*.txt 2>/dev/null | head -2); do echo "-- tail of $f"; tail -n 12 "$f"; done
echo; echo "=== 3. report structure (keys of the first and newest JSON report found)"
python3 - <<'PY'
import glob, json, os
O = "/root/Scratch-rsi/agent_a_evo12/overnight_20261129"
fs = sorted(glob.glob(O + "/**/*.json", recursive=True)) + sorted(glob.glob(O + "/**/*.jsonl", recursive=True))
print("json/jsonl files found:", len(fs))
def keys(d, p=""):
    out = []
    for k, v in d.items():
        out += keys(v, p + k + ".") if isinstance(v, dict) else [p + k]
    return out
for f in [fs[0], fs[-1]] if fs else []:
    try:
        txt = open(f).readline() if f.endswith(".jsonl") else open(f).read()
        d = json.loads(txt)
        print("--", f); print("   keys:", keys(d)[:60])
    except Exception as e:
        print("--", f, "unreadable:", e)
PY
echo; echo "=== 4. protected engine integrity (expected $EXPECT)"
for f in $P/rsi_physics*.py $E/*.py; do [ -f "$f" ] && printf "%s  %s\n" "$(sha256sum "$f" | cut -d' ' -f1)" "$f"; done | sed "s/^$EXPECT/*** MATCH *** $EXPECT/"
echo; echo "=== 5. LLM / model / network wiring inside the project (source, scripts, service files, configs)"
grep -rIn -i -E "llama|gguf|ollama|openai|anthropic|api[_-]?key|llm|transformers|torch" "$P" --include=*.py --include=*.sh --include=*.service --include=*.json --include=*.env --include=*.cfg --include=*.toml --exclude-dir=.venv --exclude-dir=.git --exclude-dir='runs*' --exclude-dir='exp*' --exclude-dir='probe_*' 2>/dev/null | grep -v -E "HANDOVER|CONTINUATION|agent_a_inspect" | head -60 || true
echo "-- (end LLM-word matches; words inside comments saying 'no LLM' also show up - read them)"
grep -rIn -E "requests\.|urllib|http\.client|socket\.|subprocess|os\.system|Popen|aiohttp|httpx" "$P" --include=*.py --exclude-dir=.venv --exclude-dir=.git 2>/dev/null | head -40 || true
echo "-- (end network/process matches)"
echo; echo "=== 6. separate LLM infrastructure (listed only, not touched)"
ls -la /srv/fl-superintelligence-labs/model-cache/gguf/ 2>/dev/null | head; ls -la /opt/llama.cpp/build/bin/llama-cli 2>/dev/null
echo "-- llama processes:"; pgrep -af "llama" | grep -v -E "pgrep|agent_a_inspect" || echo "(none running)"
echo "-- listening ports:"; ss -ltnp 2>/dev/null | head -20
echo "-- services/timers mentioning llama|agent|rsi|fl-:"; systemctl list-units --type=service --all --no-pager 2>/dev/null | grep -i -E "llama|agent|rsi|fl-" || echo "(none)"; systemctl list-timers --all --no-pager 2>/dev/null | grep -i -E "llama|agent|rsi|fl-" || true
echo "-- cron:"; crontab -l 2>/dev/null || echo "(no root crontab)"; ls /etc/cron.d 2>/dev/null
echo; echo "=== 7. the controller process itself (names of environment variables only, open model files, working dir)"
if [ -d /proc/$PID ]; then
  echo "cwd: $(readlink /proc/$PID/cwd)"; echo "cmdline: $(tr '\0' ' ' < /proc/$PID/cmdline)"
  echo "env var NAMES matching llama|model|openai|anthropic|api:"; tr '\0' '\n' < /proc/$PID/environ 2>/dev/null | cut -d= -f1 | grep -i -E "llama|model|openai|anthropic|api" || echo "(none)"
  echo "open files that look like models:"; ls -l /proc/$PID/fd 2>/dev/null | grep -i -E "gguf|\.bin|model" || echo "(none)"
  echo "network connections of the process:"; ss -tnp 2>/dev/null | grep "pid=$PID" || echo "(none)"
else echo "(process gone)"; fi
echo; echo "=== 8. earlier pilot artefacts (listed only)"
ls -la /usr/local/lib/agent_a_code_rsi_pilot.py /root/agent_a_pilot_path 2>/dev/null; ls -ld /var/tmp/agent-a-code-rsi.* 2>/dev/null || echo "(no pilot workspace found)"
echo; echo "=== 9. other services (names only, untouched)"; docker ps --format '{{.Names}}  {{.Status}}' 2>/dev/null | head; pm2 jlist 2>/dev/null | python3 -c "import sys,json;print([ (p['name'],p['pm2_env']['status']) for p in json.load(sys.stdin)])" 2>/dev/null || true
echo; echo "=== 10. sandbox features available"; systemd-run --version 2>/dev/null | head -1; id nobody 2>/dev/null
echo; echo "=== 11. git"; cd "$P" 2>/dev/null && git log --oneline -15 && git status --short | head -30
} 2>&1 | tee "$R"
echo; echo "Saved: $R   (read-only inspection; nothing was changed)"
