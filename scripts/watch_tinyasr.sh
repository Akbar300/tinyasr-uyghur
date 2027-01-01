#!/usr/bin/env bash
# Zero-token macOS keepalive & auto-stop watchdog for tinyasr-uyghur on Google Colab.
# Supports v2.0 and v2.1 pipelines, mtime-based progress selection, and a hard local
# wall-clock timeout via built-in macOS python3 so hung websockets/OAuth prompts never stall.
# Usage:
#   chmod +x scripts/watch_tinyasr.sh
#   caffeinate -di ./scripts/watch_tinyasr.sh tinyasr-gpu

set -u

SESSION="${1:-tinyasr-gpu}"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
INTERVAL_SEC="${INTERVAL_SEC:-480}"            # 8 minutes between pings
TIMEOUT_SEC="${TIMEOUT_SEC:-40}"               # Remote colab cell timeout
LOCAL_TIMEOUT_SEC="${LOCAL_TIMEOUT_SEC:-60}"   # Hard local wall-clock timeout (prevents hung websocket/OAuth)
CONFIRM_WAIT_SEC="${CONFIRM_WAIT_SEC:-90}"     # Re-check before stopping (protects stage handoffs)
REMOTE_LOG="${REMOTE_LOG:-/content/v2_1_pipeline.log}"
LOCAL_LOG="${LOCAL_LOG:-./tinyasr_watch.log}"
DONE_FILE="${DONE_FILE:-export/ALL_DONE_V2_1.ok}"
AUTO_STOP="${AUTO_STOP:-1}"                    # Set AUTO_STOP=0 to keep warm L4 alive after finish
PROC_PATTERN="${PROC_PATTERN:-label_podcasts\.py|launch_podcast_ab\.py|launch_conv_ab\.py|setup_colab_(label|train)\.sh|launch_v2_2\.py|build_v2_2_data\.py|compare_models\.py|data_gate\.py|v2_1_pipeline_bg\.py|build_v2_1_data\.py|launch_v2_1\.py|v2_0_pipeline_bg\.py|build_v2_data\.py|zapformer_v10/train\.py|colab_train_runner|checkpoint\.py|export_ug_tzf|eval_asr}"

log() {
  local line="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  printf '%s\n' "$line" | tee -a "$LOCAL_LOG"
}

notify_mac() {
  command -v osascript >/dev/null 2>&1 || return 0
  osascript -e "display notification \"$1\" with title \"TinyASR Colab Watchdog\"" >/dev/null 2>&1 || true
}

run_colab_stop_with_timeout() {
  python3 - "$COLAB_BIN" "$SESSION" "$LOCAL_TIMEOUT_SEC" <<'PY'
import subprocess, sys

colab_bin, session, timeout_sec = sys.argv[1], sys.argv[2], float(sys.argv[3])
try:
    p = subprocess.run(
        [colab_bin, "stop", "-s", session],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if p.stdout:
        sys.stdout.write(p.stdout)
    if p.stderr:
        sys.stderr.write(p.stderr)
    sys.exit(p.returncode)
except subprocess.TimeoutExpired:
    sys.stderr.write(f"LOCAL_TIMEOUT: colab stop exceeded {timeout_sec:.0f}s\n")
    sys.exit(124)
PY
}

run_colab_probe() {
  python3 - "$COLAB_BIN" "$SESSION" "$TIMEOUT_SEC" "$LOCAL_TIMEOUT_SEC" "$REMOTE_LOG" "$DONE_FILE" "$PROC_PATTERN" <<'PY'
import subprocess, sys

colab_bin, session, remote_timeout, local_timeout, remote_log, done_file, proc_pattern = sys.argv[1:8]

probe_script = r'''
import glob, os, pathlib, re, subprocess

log_path = os.environ.get("WATCH_LOG", "/content/v2_1_pipeline.log")
done_file = os.environ.get("WATCH_DONE_FILE", "export/ALL_DONE_V2_1.ok")
pattern = re.compile(
    os.environ.get(
        "WATCH_PROC",
        r"v2_1_pipeline_bg\.py|build_v2_1_data\.py|launch_v2_1\.py|v2_0_pipeline_bg\.py|build_v2_data\.py|zapformer_v10/train\.py",
    )
)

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

# 3. Check ALL_DONE flag & compare mtime of /content/*_pipeline.log vs exp/*/log/log-*
drive = pathlib.Path("/content/drive/MyDrive/tinyasr-uyghur")
done = (drive / done_file).exists()

best_train_mtime = -1.0
best_train_progress = ""
for s in (
    "exp/ug_zap_v21_qat", "exp/ug_zap_v21_s2", "exp/ug_zap_v21_s1",
    "exp/ug_zap_v20_qat", "exp/ug_zap_v20_s2", "exp/ug_zap_v20_s1",
):
    lg = drive / s / "log"
    if lg.exists():
        fs = sorted(lg.glob("log-*"), key=lambda p: p.stat().st_mtime)
        if fs:
            newest_f = fs[-1]
            try:
                mt = newest_f.stat().st_mtime
                if mt > best_train_mtime:
                    lines = [
                        ln.strip()
                        for ln in newest_f.read_text(errors="replace").splitlines()
                        if ("batch " in ln and "tot_loss" in ln) or "Saving checkpoint" in ln
                    ]
                    if lines:
                        best_train_mtime = mt
                        best_train_progress = f"{s.split('/')[-1]}: {lines[-1][:180]}"
            except Exception:
                pass

best_pipe_mtime = -1.0
best_pipe_progress = ""
pipe_candidates = set(glob.glob("/content/*_pipeline.log"))
if log_path and os.path.isfile(log_path):
    pipe_candidates.add(log_path)
for p_str in sorted(pipe_candidates):
    try:
        mt = os.path.getmtime(p_str)
        if mt > best_pipe_mtime:
            with open(p_str, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - 8192))
                chunk = f.read().decode("utf-8", errors="replace")
            lines = [ln.strip() for ln in chunk.replace("\r", "\n").splitlines() if ln.strip()]
            if lines:
                best_pipe_mtime = mt
                best_pipe_progress = f"{os.path.basename(p_str)}: {lines[-1][:180]}"
    except Exception:
        pass

# Prefer whichever log has the newer mtime (eliminates stale training lines during data prep/export)
if best_pipe_mtime >= best_train_mtime and best_pipe_progress:
    progress = best_pipe_progress
elif best_train_progress:
    progress = best_train_progress
else:
    progress = best_pipe_progress or "(no progress yet)"

print("WATCH_STATE=" + ("RUNNING" if pids else "STOPPED"))
print("WATCH_DONE=" + ("TRUE" if done else "FALSE"))
print("WATCH_PIDS=" + (",".join(pids) if pids else "none"))
print("WATCH_GPU=" + gpu)
print("WATCH_PROGRESS=" + progress)
'''

cmd = [
    colab_bin, "exec", "-s", session,
    "--timeout", str(remote_timeout),
    "--env", f"WATCH_LOG={remote_log}",
    "--env", f"WATCH_DONE_FILE={done_file}",
    "--env", f"WATCH_PROC={proc_pattern}",
]
try:
    p = subprocess.run(
        cmd,
        input=probe_script,
        capture_output=True,
        text=True,
        timeout=float(local_timeout),
    )
    if p.stdout:
        sys.stdout.write(p.stdout)
    if p.stderr:
        sys.stderr.write(p.stderr)
    sys.exit(p.returncode)
except subprocess.TimeoutExpired:
    sys.stderr.write(f"LOCAL_TIMEOUT: colab exec exceeded {float(local_timeout):.0f}s (hung websocket or auth prompt)\n")
    sys.exit(124)
PY
}

trap 'log "Watchdog exited locally (remote VM left untouched)."; exit 0' INT TERM

log "Started TinyASR watchdog | session=$SESSION | interval=${INTERVAL_SEC}s | local_timeout=${LOCAL_TIMEOUT_SEC}s | auto_stop=$AUTO_STOP | remote_log=$REMOTE_LOG | done_file=$DONE_FILE"

stopped_checks=0
notified_idle=0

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
    if [ "$AUTO_STOP" = "0" ]; then
      if [ "$notified_idle" -eq 0 ]; then
        notified_idle=1
        notify_mac "TinyASR pipeline finished! L4 kept alive (AUTO_STOP=0) for next stage."
      fi
      log "ALL_DONE=TRUE & IDLE (AUTO_STOP=0, keeping VM warm) | GPU=$gpu | $progress"
      sleep "$INTERVAL_SEC"
      continue
    fi
    log "ALL_DONE=TRUE & STOPPED | $progress | Running colab stop..."
    stop_out="$(run_colab_stop_with_timeout 2>&1)"
    stop_rc=$?
    log "colab stop finished (exit $stop_rc): $(printf '%s' "$stop_out" | tr '\n' ' ')"
    notify_mac "TinyASR Uyghur pipeline finished! Artifacts saved to Drive; VM stopped."
    exit "$stop_rc"
  fi

  if [ "$state" = "RUNNING" ]; then
    stopped_checks=0
    notified_idle=0
    log "ALIVE | pids=$pids | GPU=$gpu | $progress"
    sleep "$INTERVAL_SEC"
  elif [ "$state" = "STOPPED" ]; then
    if [ "$AUTO_STOP" = "0" ]; then
      if [ "$notified_idle" -eq 0 ]; then
        notified_idle=1
        notify_mac "TinyASR job exited; L4 kept alive (AUTO_STOP=0) for next stage."
      fi
      log "IDLE (AUTO_STOP=0, keeping VM warm) | GPU=$gpu | last: $progress"
      sleep "$INTERVAL_SEC"
      continue
    fi
    if [ "$stopped_checks" -eq 0 ]; then
      stopped_checks=1
      log "NO PROCESS DETECTED | GPU=$gpu | last: $progress | Re-checking in ${CONFIRM_WAIT_SEC}s before stopping VM..."
      sleep "$CONFIRM_WAIT_SEC"
    else
      log "CONFIRMED EXITED | last: $progress | Running colab stop..."
      stop_out="$(run_colab_stop_with_timeout 2>&1)"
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
