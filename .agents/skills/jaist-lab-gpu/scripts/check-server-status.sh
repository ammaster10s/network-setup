#!/usr/bin/env bash
# check-server-status.sh
# Pre-flight verification script invoked by AI agents BEFORE launching any GPU or heavy CPU task.

set -uo pipefail

HOST_SHORT="$(hostname -s 2>/dev/null || hostname)"
ARCH="$(uname -m)"
CURRENT_USER="${USER:-$(whoami)}"

echo "=== JAIST LAB PRE-FLIGHT CHECK (${HOST_SHORT} · ${ARCH} · user=${CURRENT_USER}) ==="

# 1. Check Active Booking Status
BOOKING_FILE="/run/lab-booking.json"
[[ ! -f "$BOOKING_FILE" ]] && BOOKING_FILE="/nas/shared/.bookings/${HOST_SHORT}.json"

if [[ -f "$BOOKING_FILE" ]] && command -v python3 >/dev/null 2>&1; then
  python3 - "$BOOKING_FILE" "$CURRENT_USER" <<'PY'
import json, sys, time
path, cur_user = sys.argv[1], sys.argv[2]
try:
    d = json.load(open(path))
    now = time.time()
    active = d.get("active", False) and (d.get("end_epoch", now + 1) > now)
    holder = d.get("username", "")
    window = d.get("window_jst", "active slot")
    proj = d.get("project", "")
    if not active:
        print("BOOKING_STATUS=AVAILABLE")
        print("NO_ACTIVE_BOOKING=1")
        print("BOOKING_CONFLICT=0")
    elif holder == cur_user:
        print("BOOKING_STATUS=CONFIRMED_HOLDER")
        print(f"BOOKING_HOLDER={holder}")
        print(f"BOOKING_WINDOW={window}")
        print("BOOKING_CONFLICT=0")
    else:
        print("BOOKING_STATUS=CONFLICT_IN_USE")
        print(f"BOOKING_HOLDER={holder}")
        print(f"BOOKING_PROJECT={proj}")
        print(f"BOOKING_WINDOW={window}")
        print("BOOKING_CONFLICT=1")
except Exception as e:
    print(f"BOOKING_STATUS=UNKNOWN ({e})")
    print("BOOKING_CONFLICT=0")
PY
else
  echo "BOOKING_STATUS=NO_BOOKING_FILE_ON_THIS_HOST"
  echo "BOOKING_CONFLICT=0"
fi

# 2. Warn if someone logged directly into dgx-02 (Worker of 2-DGX coupled pair)
if [[ "$HOST_SHORT" == "dgx-02" ]]; then
  echo "WARNING_WORKER_NODE=dgx-02 is the coupled worker for dgx-01. Launch 256GB jobs from dgx-01 instead!"
fi

# 3. Check Memory & systemd cgroup slice limits
if [[ -f /proc/meminfo ]]; then
  awk '/MemTotal/{t=$2/1048576} /MemAvailable/{a=$2/1048576} END{printf "SYSTEM_RAM_GB=%.1f_used_of_%.1f_total (%.1f_GB_available)\n", t-a, t, a}' /proc/meminfo
fi

if command -v systemctl >/dev/null 2>&1; then
  MEM_MAX="$(systemctl show user-.slice -p MemoryMax --value 2>/dev/null || true)"
  if [[ -n "$MEM_MAX" && "$MEM_MAX" != "infinity" && "$MEM_MAX" =~ ^[0-9]+$ ]]; then
    awk -v m="$MEM_MAX" 'BEGIN{printf "USER_SLICE_MEMORY_CAP_GB=%.1f\n", m/1073741824}'
  fi
fi

# 4. Check NVIDIA GPU Utilization & Running Processes
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "--- GPU SUMMARY ---"
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi -L
  PROCS="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)"
  if [[ -n "$PROCS" ]]; then
    echo "ACTIVE_GPU_PROCESSES:"
    echo "$PROCS"
  else
    echo "ACTIVE_GPU_PROCESSES=NONE"
  fi
fi

# 5. Check QNAP NAS Mounts & Hugging Face Cache Env
if [[ -d /nas ]]; then
  NAS_FSTYPE="$(df -T /nas 2>/dev/null | awk 'NR==2{print $2}')"
  echo "NAS_MOUNT_STATUS=/nas (${NAS_FSTYPE:-present})"
else
  echo "NAS_MOUNT_STATUS=MISSING_/nas_NOT_MOUNTED"
fi

echo "HF_HUB_CACHE=${HF_HUB_CACHE:-UNSET (expected /nas/models/huggingface/hub)}"
echo "HF_HOME=${HF_HOME:-UNSET (expected ~/.cache/huggingface)}"
