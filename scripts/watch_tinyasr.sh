#!/usr/bin/env bash
# Zero-token macOS keepalive & auto-stop watchdog for tinyasr-uyghur on Google Colab.
# Usage:
#   chmod +x scripts/watch_tinyasr.sh
#   caffeinate -di ./scripts/watch_tinyasr.sh tinyasr-gpu

set -u

SESSION="${1:-tinyasr-gpu}"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
INTERVAL_SEC="${INTERVAL_SEC:-480}"        # 8 minutes between pings
TIMEOUT_SEC="${TIMEOUT_SEC:-40}"           # Fail fast on hung websockets
CONFIRM_WAIT_SEC="${CONFIRM_WAIT_SEC:-90}" # Re-check before stopping (protects stage handoffs)
REMOTE_LOG="${REMOTE_LOG:-/content/v2_0_pipeline.log}"
LOCAL_LOG="${LOCAL_LOG:-./tinyasr_watch.log}"
DONE_FILE="${DONE_FILE:-export/ALL_DONE_V2_0.ok}"
PROC_PATTERN="${PROC_PATTERN:-v2_0_pipeline_bg\.py|build_v2_data\.py|zapformer_v10/train\.py|colab_train_runner|checkpoint\.py|export_ug_tzf|eval_asr}"

log() {
  local line="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  printf '%s\n' "$line" | tee -a "$LOCAL_LOG"
}

notify_mac() {
  command -v osascript >/dev/null 2>&1 || return 0
  osascript -e "display notification \"$1\" with title \"TinyASR Colab Watchdog\"" >/dev/null 2>&1 || true
}

run_colab_probe() {
  "$COLAB_BIN" exec -s "$SESSION" --timeout "$TIMEOUT_SEC" \
    --env "WATCH_LOG=$REMOTE_LOG" \
    --env "WATCH_DONE_FILE=$DONE_FILE" \
    --env "WATCH_PROC=$PROC_PATTERN" <<'PY'
import os, pathlib, re, subprocess

log_path = os.environ.get("WATCH_LOG", "/content/v2_0_pipeline.log")
done_file = os.environ.get("WATCH_DONE_FILE", "export/ALL_DONE_V2_0.ok")
pattern = re.compile(os.environ.get("WATCH_PROC", r"v2_0_pipeline_bg\.py|build_v2_data\.py|zapformer_v10/train\.py"))

# 1. Check whether any pipeline / training / export / eval process is alive
ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True)
pids = []
for line in ps.stdout.splitlines()[1:]:
    if "ipykernel_launcher" in line or "ps -eo" in line:
        continue
    if pattern.search(line):
        parts = line.strip().split(None, 1)
        if parts and parts[0].isdigit() and int(parts[0]) != os.getpid():
            pids.append(parts[0])

# 2. Sample GPU utilization & VRAM
gpu = "n/a"
try:
    nv = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5
    )
    if nv.returncode == 0 and nv.stdout.strip():
        u, used, tot = [x.strip() for x in nv.stdout.strip().splitlines()[0].split(",")]
        gpu = f"{u}% ({used}/{tot} MiB)"
except Exception:
    pass

# 3. Check ALL_DONE flag & extract latest progress line
drive = pathlib.Path("/content/drive/MyDrive/tinyasr-uyghur")
done = (drive / done_file).exists()

progress = ""
for s in ("exp/ug_zap_v20_qat", "exp/ug_zap_v20_s2", "exp/ug_zap_v20_s1"):
    lg = drive / s / "log"
    if lg.exists():
        fs = sorted(lg.glob("log-*"))
        if fs:
            try:
                lines = [ln.strip() for ln in fs[-1].read_text(errors="replace").splitlines() if ("batch " in ln and "tot_loss" in ln) or "Saving checkpoint" in ln]
                if lines:
                    progress = f"{s.split('/')[-1]}: {lines[-1][:180]}"
                    break
            except Exception:
                pass

if not progress and os.path.isfile(log_path):
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 8192))
            chunk = f.read().decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in chunk.replace("\r", "\n").splitlines() if ln.strip()]
        progress = (lines[-1] if lines else "(empty log)")[:200]
    except Exception as e:
        progress = f"(log read error: {e})"

print("WATCH_STATE=" + ("RUNNING" if pids else "STOPPED"))
print("WATCH_DONE=" + ("TRUE" if done else "FALSE"))
print("WATCH_PIDS=" + (",".join(pids) if pids else "none"))
print("WATCH_GPU=" + gpu)
print("WATCH_PROGRESS=" + (progress or "(no progress yet)"))
PY
}

trap 'log "Watchdog exited locally (remote VM left untouched)."; exit 0' INT TERM

log "Started TinyASR watchdog | session=$SESSION | interval=${INTERVAL_SEC}s | remote_log=$REMOTE_LOG"

stopped_checks=0

while true; do
  output="$(run_colab_probe 2>&1)"
  rc=$?

  if [ "$rc" -ne 0 ]; then
    if printf '%s\n' "$output" | grep -Eqi "No active session|not found|404|401|was stopped"; then
      log "Session is already gone/reclaimed. Exiting watchdog. Details: $(printf '%s' "$output" | tr '\n' ' ' | cut -c1-180)"
      notify_mac "Colab session ended or was reclaimed."
      exit 0
    fi
    log "WARN: probe failed (exit $rc); keeping VM alive and retrying in ${INTERVAL_SEC}s. Details: $(printf '%s' "$output" | tr '\n' ' ' | cut -c1-180)"
    sleep "$INTERVAL_SEC"
    continue
  fi

  state="$(printf '%s\n' "$output" | sed -n 's/^WATCH_STATE=//p' | tail -n 1)"
  done_flag="$(printf '%s\n' "$output" | sed -n 's/^WATCH_DONE=//p' | tail -n 1)"
  pids="$(printf '%s\n' "$output" | sed -n 's/^WATCH_PIDS=//p' | tail -n 1)"
  gpu="$(printf '%s\n' "$output" | sed -n 's/^WATCH_GPU=//p' | tail -n 1)"
  progress="$(printf '%s\n' "$output" | sed -n 's/^WATCH_PROGRESS=//p' | tail -n 1)"

  if [ "$done_flag" = "TRUE" ] && [ "$state" = "STOPPED" ]; then
    log "ALL_DONE=TRUE & STOPPED | $progress | Running colab stop..."
    stop_out="$("$COLAB_BIN" stop -s "$SESSION" 2>&1)"
    stop_rc=$?
    log "colab stop finished (exit $stop_rc): $(printf '%s' "$stop_out" | tr '\n' ' ')"
    notify_mac "TinyASR Uyghur v2.0 finished! ug_v2.0.tzf.gz saved to Drive; VM stopped."
    exit "$stop_rc"
  fi

  if [ "$state" = "RUNNING" ]; then
    stopped_checks=0
    log "ALIVE | pids=$pids | GPU=$gpu | $progress"
    sleep "$INTERVAL_SEC"
  elif [ "$state" = "STOPPED" ]; then
    if [ "$stopped_checks" -eq 0 ]; then
      stopped_checks=1
      log "NO PROCESS DETECTED | GPU=$gpu | last: $progress | Re-checking in ${CONFIRM_WAIT_SEC}s before stopping VM..."
      sleep "$CONFIRM_WAIT_SEC"
    else
      log "CONFIRMED EXITED | last: $progress | Running colab stop..."
      stop_out="$("$COLAB_BIN" stop -s "$SESSION" 2>&1)"
      stop_rc=$?
      log "colab stop finished (exit $stop_rc): $(printf '%s' "$stop_out" | tr '\n' ' ')"
      notify_mac "Training exited; Colab VM stopped."
      exit "$stop_rc"
    fi
  else
    log "WARN: unexpected probe output; retrying in ${INTERVAL_SEC}s: $(printf '%s' "$output" | tr '\n' ' ' | cut -c1-180)"
    sleep "$INTERVAL_SEC"
  fi
done
