#!/bin/bash
# launch_patchbay.sh: RunPod/Azure launcher for patchbay (1x NVIDIA A40, Qwen/Qwen3-14B).
#
# ISOLATION SLOT (config/resource_slot.json):
#   - Pod name: pb-<stamp>-<rand> (PB_POD_PREFIX="pb-"), guarded 24/7 by dedicated
#     patchbay-reaper.timer on vm-afriat-control via PB_LIFETIME_S.
#   - Isolated Azure Blob prefix: patchbay/runs/<phase>_<stamp>/.
#   - Isolated SSH tunnel port: 19100 + slot (19100..19109).
#   - Isolated pod log dir: /var/log/pb and runtime dir /run/pb.
#   - Hard project budget cap: config/budget.json ($25.00 across logs/budget.tsv + logs/api_spend.tsv).
#   - Stages read-only emotion_bank (+ optional pilot0_calibration.json) ONLY into a temporary
#     tarball (NEVER leaves assets/ in the repository root).
#
# Usage:
#   ./scripts/launch_patchbay.sh --mode pilot1b --dry-run-local
#       $0 offline guard check (bash -n, slot/cap check, staged tarball + SHA-256 verification).
#   ./scripts/launch_patchbay.sh --mode pilot1b
#       $0 live Secure Cloud dry-run (checks live A40 price, stock, 0 active pb- pods, cap).
#   ./scripts/launch_patchbay.sh --mode pilot1b --confirm-cost <WORST>
#       Launches live 1x NVIDIA A40 patchbay pod via vm-afriat-control detached systemd unit
#       (pass --local to supervise directly in the current shell instead of via control VM).

set +x +v +a
set -uo pipefail
umask 077
export LC_ALL=C
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
unset SSLKEYLOGFILE

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
# shellcheck disable=SC1091
. "$HERE/lib/pod_ssh.sh"

readonly API="https://api.runpod.io/v2"
readonly PB_POD_PREFIX="pb-"
PULL_ALLOWANCE_MIN=20
readonly EXFIL_GRACE_S=240
readonly KEYCHAIN_SERVICE="${PB_KEYCHAIN_SERVICE:-scale-invariance-runpod-write}"
readonly KEY_FILE="${PB_RUNPOD_KEY_FILE:-/etc/afriat/runpod.key}"
LEDGER="${PB_BUDGET_TSV:-$ROOT/logs/budget.tsv}"
API_LEDGER="${PB_API_SPEND_TSV:-$ROOT/logs/api_spend.tsv}"

RG="${PB_AZURE_RG:-rg-afriat}"
VM_NAME="${PB_CONTROL_VM:-vm-afriat-control}"
VM_USER="${PB_CONTROL_USER:-ubuntu}"
VM_SSH_KEY="${PB_VM_SSH_KEY:-$HOME/.ssh/id_ed25519}"

MODEL_ID="Qwen/Qwen3-14B"
GPU_ID="NVIDIA A40"
LIFETIME_MIN="150"
LIFETIME_SET=0
DISK_GB="120"
MAX_NEW_TOKENS="1536"
MAX_TOKENS_SET=0
MODE_ARG=""
PILOT0_JSON=""
PILOT0_SHA256=""
PHASE="pilot01"
N_PILOT0_GAMES="6"
N_OPENLOOP="6"
N_PILOT1_GAMES="6"
N_SINGLE="12"
N_CASCADE="6"
N_TWOHOP="6"
N_STAGE_A="4"
N_STAGE_A_SET=0
N_STAGE_B="4"
N_STAGE_B_SET=0
TOP_K_PROMOTE="5"
DOSES="0.050,0.065"
SAVE_BANK_NPZ="1"
AGENT_DIAL_ALPHA="0.055"
ROSTER="curated16"
MAX_BATCH_SIZE="24"
SHARD_INDEX="0"
NUM_SHARDS="1"
CELL_CHUNK_SIZE="0"
RESUME_MATRIX_JSON=""
STAGE0_JSON=""
ALLOW_PARALLEL_PB="0"
SKIP_VM_SYNC=0
DTYPE="bfloat16"
SEED="20261130"
SYNC_INTERVAL_S="60"
SLOT="${PB_SLOT:-0}"
DC="any"
BY_TAG=0
CONFIRM=""
MAX_WORST_USD="2.50"
DRY_RUN_LOCAL=0
OFFLINE_PRICE=""
EXEC_MODE="auto"
STAMP_OVERRIDE=""
AZ_ACCOUNT="${PB_AZURE_STORAGE_ACCOUNT:-stafriat5e1ae527}"
AZ_CONTAINER="${PB_AZURE_CONTAINER:-afriat-runs}"
AZ_PREFIX="${PB_AZURE_PREFIX:-patchbay}"

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run-local|--offline) DRY_RUN_LOCAL=1 ;;
    --confirm-cost) CONFIRM="${2:-}"; shift ;;
    --confirm-cost=*) CONFIRM="${1#*=}" ;;
    --max-worst-usd) MAX_WORST_USD="${2:-}"; shift ;;
    --offline-price) OFFLINE_PRICE="${2:-}"; shift ;;
    --mode) MODE_ARG="${2:-}"; shift ;;
    --mode=*) MODE_ARG="${1#*=}" ;;
    --pilot0-json) PILOT0_JSON="${2:-}"; shift ;;
    --pilot0-json=*) PILOT0_JSON="${1#*=}" ;;
    --local) EXEC_MODE="local" ;;
    --remote) EXEC_MODE="remote" ;;
    --stamp) STAMP_OVERRIDE="${2:-}"; shift ;;
    --gpu-id) GPU_ID="${2:-}"; shift ;;
    --lifetime-min) LIFETIME_MIN="${2:-}"; LIFETIME_SET=1; shift ;;
    --disk-gb) DISK_GB="${2:-}"; shift ;;
    --dc) DC="${2:-}"; shift ;;
    --max-new-tokens) MAX_NEW_TOKENS="${2:-}"; MAX_TOKENS_SET=1; shift ;;
    --n-pilot0-games) N_PILOT0_GAMES="${2:-}"; shift ;;
    --n-openloop) N_OPENLOOP="${2:-}"; shift ;;
    --n-pilot1-games) N_PILOT1_GAMES="${2:-}"; shift ;;
    --n-single) N_SINGLE="${2:-}"; shift ;;
    --n-cascade) N_CASCADE="${2:-}"; shift ;;
    --n-twohop) N_TWOHOP="${2:-}"; shift ;;
    --n-stage-a) N_STAGE_A="${2:-}"; N_STAGE_A_SET=1; shift ;;
    --n-stage-b) N_STAGE_B="${2:-}"; N_STAGE_B_SET=1; shift ;;
    --top-k-promote) TOP_K_PROMOTE="${2:-}"; shift ;;
    --doses) DOSES="${2:-}"; shift ;;
    --save-bank-npz) SAVE_BANK_NPZ="1" ;;
    --no-save-bank-npz) SAVE_BANK_NPZ="0" ;;
    --agent-dial-alpha) AGENT_DIAL_ALPHA="${2:-}"; shift ;;
    --roster) ROSTER="${2:-}"; shift ;;
    --max-batch-size) MAX_BATCH_SIZE="${2:-}"; shift ;;
    --shard-index) SHARD_INDEX="${2:-}"; shift ;;
    --num-shards) NUM_SHARDS="${2:-}"; shift ;;
    --cell-chunk-size) CELL_CHUNK_SIZE="${2:-}"; shift ;;
    --resume-matrix-json) RESUME_MATRIX_JSON="${2:-}"; shift ;;
    --stage0-json) STAGE0_JSON="${2:-}"; shift ;;
    --allow-parallel-pb) ALLOW_PARALLEL_PB="${2:-}"; shift ;;
    --skip-vm-sync) SKIP_VM_SYNC=1 ;;
    --dtype) DTYPE="${2:-}"; shift ;;
    --seed) SEED="${2:-}"; shift ;;
    --sync-interval-s) SYNC_INTERVAL_S="${2:-}"; shift ;;
    --slot) SLOT="${2:-}"; shift ;;
    --image-by-tag) BY_TAG=1 ;;
    --az-account) AZ_ACCOUNT="${2:-}"; shift ;;
    --az-container) AZ_CONTAINER="${2:-}"; shift ;;
    --az-prefix) AZ_PREFIX="${2:-}"; shift ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) printf 'unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
  shift
done

say() { printf '%s\n' "$*"; }
die() { local c="$1"; shift; printf 'STOP: %s\n' "$*" >&2; exit "$c"; }
sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

if [ -n "$MODE_ARG" ]; then
  case "$MODE_ARG" in
    both|pilot01) PHASE="pilot01" ;;
    pilot0)       PHASE="pilot0" ;;
    pilot1)       PHASE="pilot1" ;;
    pilot1b)      PHASE="pilot1b" ;;
    pilot2)       PHASE="pilot2" ;;
    pilot3)       PHASE="pilot3" ;;
    pilot4)       PHASE="pilot4" ;;
    pilot5a)      PHASE="pilot5a" ;;
    pilot5b)      PHASE="pilot5b" ;;
    *) die 2 "--mode must be both|pilot01|pilot0|pilot1|pilot1b|pilot2|pilot3|pilot4|pilot5a|pilot5b (got: $MODE_ARG)" ;;
  esac
elif [ -n "$PILOT0_JSON" ]; then
  PHASE="pilot1"
else
  PHASE="pilot01"
fi

if [ "$PHASE" = "pilot5a" ]; then
  PULL_ALLOWANCE_MIN=15
  [ "$LIFETIME_SET" = 1 ] || LIFETIME_MIN="75"
  [ "$MAX_TOKENS_SET" = 1 ] || MAX_NEW_TOKENS="256"
  [ "$N_STAGE_B_SET" = 1 ] || N_STAGE_B="8"
elif [ "$PHASE" = "pilot5b" ]; then
  PULL_ALLOWANCE_MIN=15
  [ "$LIFETIME_SET" = 1 ] || LIFETIME_MIN="95"
  [ "$MAX_TOKENS_SET" = 1 ] || MAX_NEW_TOKENS="320"
  [ "$N_STAGE_B_SET" = 1 ] || N_STAGE_B="32"
elif [ "$PHASE" = "pilot4" ]; then
  PULL_ALLOWANCE_MIN=15
  [ "$LIFETIME_SET" = 1 ] || LIFETIME_MIN="75"
  [ "$MAX_TOKENS_SET" = 1 ] || MAX_NEW_TOKENS="256"
elif [ "$PHASE" = "pilot3" ]; then
  PULL_ALLOWANCE_MIN=15
  [ "$LIFETIME_SET" = 1 ] || LIFETIME_MIN="85"
  [ "$MAX_TOKENS_SET" = 1 ] || MAX_NEW_TOKENS="512"
  [ "$N_STAGE_A_SET" = 1 ] || N_STAGE_A="6"
elif [ "$PHASE" = "pilot2" ]; then
  PULL_ALLOWANCE_MIN=15
  [ "$LIFETIME_SET" = 1 ] || LIFETIME_MIN="70"
  [ "$MAX_TOKENS_SET" = 1 ] || MAX_NEW_TOKENS="512"
elif [ "$PHASE" = "pilot1b" ]; then
  if [ -z "$PILOT0_JSON" ]; then
    if [ -f "$ROOT/runs/pilot1_20261130T201305Z/unpacked/pilot0_calibration.json" ]; then
      PILOT0_JSON="$ROOT/runs/pilot1_20261130T201305Z/unpacked/pilot0_calibration.json"
    elif [ -f "$ROOT/.vm_assets/pilot0_calibration.json" ]; then
      PILOT0_JSON="$ROOT/.vm_assets/pilot0_calibration.json"
    else
      die 2 "--mode pilot1b requires verified pilot0_calibration.json (pass --pilot0-json)"
    fi
  fi
  PULL_ALLOWANCE_MIN=15
  [ "$LIFETIME_SET" = 1 ] || LIFETIME_MIN="60"
  [ "$MAX_TOKENS_SET" = 1 ] || MAX_NEW_TOKENS="512"
elif [ "$PHASE" = "pilot1" ]; then
  [ -n "$PILOT0_JSON" ] || die 2 "--mode pilot1 requires --pilot0-json <path>"
  PULL_ALLOWANCE_MIN=15
  [ "$LIFETIME_SET" = 1 ] || LIFETIME_MIN="75"
  [ "$MAX_TOKENS_SET" = 1 ] || MAX_NEW_TOKENS="512"
fi

if [ -n "$PILOT0_JSON" ]; then
  [ -f "$PILOT0_JSON" ] || die 2 "--pilot0-json file not found: $PILOT0_JSON"
  PILOT0_SHA256="$(sha256_of "$PILOT0_JSON")"
  python3 - "$PILOT0_JSON" <<'PY' || die 2 "invalid --pilot0-json (must pass Pilot 0 hard gate)"
import json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
gate = d.get("gate") or {}
mb = d.get("mechanics_bakeoff") or {}
assert gate.get("pilot0_gate_passed") is True, "pilot0_gate_passed != True"
assert float(gate.get("selected_alpha", 0.0)) > 0.0, "missing selected_alpha"
assert len(gate.get("locked_axes") or []) >= 1, "missing locked_axes"
assert mb.get("selected_variant") in ("variant_a_shrinking_pie", "variant_b_milestone_tension"), "bad selected_variant"
PY
fi

if [ "${PB_OFFLINE_DRY_RUN:-0}" = "1" ]; then
  DRY_RUN_LOCAL=1
fi
if [ "$DRY_RUN_LOCAL" = 1 ] && [ -n "$CONFIRM" ]; then
  die 2 "cannot combine --dry-run-local with --confirm-cost"
fi
if [ "$DRY_RUN_LOCAL" = 1 ] && [ -z "$OFFLINE_PRICE" ]; then
  OFFLINE_PRICE="0.59"
fi

for t in curl jq ssh ssh-keygen python3 perl tar; do
  command -v "$t" >/dev/null 2>&1 || die 2 "$t not found"
done

case "$DTYPE" in bfloat16|float16|float32) ;; *) die 2 "--dtype must be bfloat16|float16|float32" ;; esac
[[ "$LIFETIME_MIN" =~ ^[0-9]+$ ]] && [ "$LIFETIME_MIN" -ge 5 ] && [ "$LIFETIME_MIN" -le 180 ] ||
  die 2 "--lifetime-min must be 5..180"
[[ "$DISK_GB" =~ ^[0-9]+$ ]] && [ "$DISK_GB" -ge 100 ] && [ "$DISK_GB" -le 300 ] ||
  die 2 "--disk-gb must be 100..300 (120 GB default for Qwen/Qwen3-14B in /models/hf_cache)"
[[ "$MAX_NEW_TOKENS" =~ ^[0-9]+$ ]] && [ "$MAX_NEW_TOKENS" -ge 64 ] && [ "$MAX_NEW_TOKENS" -le 4096 ] ||
  die 2 "--max-new-tokens must be 64..4096"
[[ "$N_PILOT0_GAMES" =~ ^[0-9]+$ ]] && [ "$N_PILOT0_GAMES" -ge 1 ] && [ "$N_PILOT0_GAMES" -le 64 ] ||
  die 2 "--n-pilot0-games must be 1..64"
[[ "$N_OPENLOOP" =~ ^[0-9]+$ ]] && [ "$N_OPENLOOP" -ge 1 ] && [ "$N_OPENLOOP" -le 64 ] ||
  die 2 "--n-openloop must be 1..64"
[[ "$N_PILOT1_GAMES" =~ ^[0-9]+$ ]] && [ "$N_PILOT1_GAMES" -ge 1 ] && [ "$N_PILOT1_GAMES" -le 64 ] ||
  die 2 "--n-pilot1-games must be 1..64"
[[ "$N_SINGLE" =~ ^[0-9]+$ ]] && [ "$N_SINGLE" -ge 1 ] && [ "$N_SINGLE" -le 64 ] ||
  die 2 "--n-single must be 1..64"
[[ "$N_CASCADE" =~ ^[0-9]+$ ]] && [ "$N_CASCADE" -ge 1 ] && [ "$N_CASCADE" -le 64 ] ||
  die 2 "--n-cascade must be 1..64"
[[ "$N_TWOHOP" =~ ^[0-9]+$ ]] && [ "$N_TWOHOP" -ge 1 ] && [ "$N_TWOHOP" -le 64 ] ||
  die 2 "--n-twohop must be 1..64"
[[ "$N_STAGE_A" =~ ^[0-9]+$ ]] && [ "$N_STAGE_A" -ge 1 ] && [ "$N_STAGE_A" -le 64 ] ||
  die 2 "--n-stage-a must be 1..64"
[[ "$N_STAGE_B" =~ ^[0-9]+$ ]] && [ "$N_STAGE_B" -ge 1 ] && [ "$N_STAGE_B" -le 64 ] ||
  die 2 "--n-stage-b must be 1..64"
[[ "$TOP_K_PROMOTE" =~ ^[0-9]+$ ]] && [ "$TOP_K_PROMOTE" -ge 1 ] && [ "$TOP_K_PROMOTE" -le 28 ] ||
  die 2 "--top-k-promote must be 1..28"
[[ "$DOSES" =~ ^[0-9]+(\.[0-9]+)?(,[0-9]+(\.[0-9]+)?)*$ ]] ||
  die 2 "--doses must be comma-separated positive numbers (got: $DOSES)"
[[ "$AGENT_DIAL_ALPHA" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v a="$AGENT_DIAL_ALPHA" 'BEGIN {exit !(a > 0 && a <= 0.25)}' ||
  die 2 "--agent-dial-alpha must be in (0, 0.25]"
[[ "$SEED" =~ ^[0-9]+$ ]] || die 2 "--seed must be a non-negative integer"
[[ "$SHARD_INDEX" =~ ^[0-9]+$ ]] || die 2 "--shard-index must be a non-negative integer"
[[ "$NUM_SHARDS" =~ ^[0-9]+$ ]] && [ "$NUM_SHARDS" -ge 1 ] && [ "$NUM_SHARDS" -le 32 ] ||
  die 2 "--num-shards must be 1..32"
[ "$SHARD_INDEX" -lt "$NUM_SHARDS" ] || die 2 "--shard-index ($SHARD_INDEX) must be < --num-shards ($NUM_SHARDS)"
[[ "$CELL_CHUNK_SIZE" =~ ^[0-9]+$ ]] || die 2 "--cell-chunk-size must be a non-negative integer"
[[ "$ALLOW_PARALLEL_PB" =~ ^[0-9]+$ ]] && [ "$ALLOW_PARALLEL_PB" -le 10 ] ||
  die 2 "--allow-parallel-pb must be 0..10"
[[ "$SYNC_INTERVAL_S" =~ ^[0-9]+$ ]] && [ "$SYNC_INTERVAL_S" -ge 15 ] && [ "$SYNC_INTERVAL_S" -le 300 ] ||
  die 2 "--sync-interval-s must be 15..300"
[[ "$MAX_WORST_USD" =~ ^[0-9]+(\.[0-9]{1,2})?$ ]] || die 2 "--max-worst-usd must be numeric USD"
if [ -n "$CONFIRM" ]; then
  [[ "$CONFIRM" =~ ^[0-9]+(\.[0-9]{1,2})?$ ]] || die 2 "--confirm-cost must be numeric USD, got: $CONFIRM"
fi
if [ -n "$STAMP_OVERRIDE" ]; then
  [[ "$STAMP_OVERRIDE" =~ ^[0-9]{8}T[0-9]{6}Z$ ]] || die 2 "--stamp must match YYYYMMDDTHHMMSSZ"
fi
pb_set_slot "$SLOT" 2>/dev/null || die 2 "--slot must be 0..9"
[[ "$DC" =~ ^(us|any|[A-Z0-9-]+(,[A-Z0-9-]+)*)$ ]] || die 2 "--dc must be us, any, or comma-separated IDs"

# Syntax check all three launch stack shell scripts upfront
BOOT="$HERE/pod/boot_patchbay.sh"
POD_SSH="$HERE/lib/pod_ssh.sh"
[ -f "$POD_SSH" ] || die 2 "missing scripts/lib/pod_ssh.sh"
[ -f "$BOOT" ] || die 2 "missing scripts/pod/boot_patchbay.sh"
bash -n "$POD_SSH" || die 2 "pod_ssh.sh has a syntax error"
bash -n "$BOOT" || die 2 "boot_patchbay.sh has a syntax error"
bash -n "$0" || die 2 "launch_patchbay.sh has a syntax error"
[ -f "$ROOT/scripts/run_patchbay_pilot.py" ] || die 2 "missing scripts/run_patchbay_pilot.py"
[ -f "$ROOT/pyproject.toml" ] || die 2 "missing pyproject.toml"
[ -d "$ROOT/src/patchbay" ] || die 2 "missing src/patchbay/"

# Validate resource slot isolation and hard project budget cap
SLOT_JSON="$ROOT/config/resource_slot.json"
[ -f "$SLOT_JSON" ] || die 2 "missing config/resource_slot.json"
SLOT_PFX="$(jq -r '.pod_prefix // empty' "$SLOT_JSON")"
SLOT_ENV="$(jq -r '.env_prefix // empty' "$SLOT_JSON")"
SLOT_PORT="$(jq -r '.port_base // empty' "$SLOT_JSON")"
[ "$SLOT_PFX" = "pb-" ] && [ "$SLOT_ENV" = "PB_" ] && [ "$SLOT_PORT" = "19100" ] ||
  die 2 "config/resource_slot.json mismatch (expected pb-/PB_/19100)"

BUDGET_USD="$(jq -r '.total_usd // empty' "$ROOT/config/budget.json" 2>/dev/null || true)"
[[ "$BUDGET_USD" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die 2 "config/budget.json: missing or invalid total_usd"
BUDGET_USD="$(printf '%.2f' "$BUDGET_USD")"
awk -v m="$MAX_WORST_USD" -v cap="$BUDGET_USD" 'BEGIN {exit !(m <= cap + 1e-9)}' ||
  die 2 "REFUSED: --max-worst-usd \$$MAX_WORST_USD exceeds project budget cap \$$BUDGET_USD"

readonly DEFAULT_VLLM_IMAGE_TAG="vllm/vllm-openai:v0.30.0"
readonly DEFAULT_VLLM_IMAGE_DIGEST="sha256:8a69ffad015f138d7170c4ddc429e230a3bc1c1719f67e14324749df200a4b90"

PINS="$ROOT/config/pins.json"
[ -f "$PINS" ] || die 2 "missing config/pins.json"
DIGEST="$(jq -r '.vllm_image.index_digest // .image.index_digest // .container_image.index_digest // empty' "$PINS")"
if [ -z "$DIGEST" ]; then
  DIGEST="${PB_IMAGE_DIGEST:-$DEFAULT_VLLM_IMAGE_DIGEST}"
fi
[[ "$DIGEST" =~ ^sha256:[0-9a-f]{64}$ ]] || die 2 "invalid container image digest: $DIGEST"
IMAGE="vllm/vllm-openai@$DIGEST"
if [ "$BY_TAG" = 1 ]; then
  IMAGE="$(jq -r '.vllm_image.tag // .image.tag // .container_image.tag // empty' "$PINS")"
  [ -n "$IMAGE" ] || IMAGE="${PB_IMAGE_TAG:-$DEFAULT_VLLM_IMAGE_TAG}"
fi

# Resolve pinned revision for Qwen/Qwen3-14B (supports array or object schemas in pins.json)
MODEL_REV="$(jq -r --arg r "$MODEL_ID" '
  if (.models | type) == "array" then
    (.models[] | select(.repo == $r) | .revision // empty)
  elif (.models | type) == "object" then
    (if (.models[$r] | type) == "object" then .models[$r].revision else .models[$r] end // empty)
  elif (.model | type) == "object" and (.model.repo == $r) then
    (.model.revision // empty)
  else
    empty
  end
' "$PINS" | head -n 1)"
[ -n "$MODEL_REV" ] || die 2 "model $MODEL_ID is missing a pinned revision in config/pins.json"
[[ "$MODEL_REV" =~ ^[0-9a-f]{40}$ ]] || die 2 "model $MODEL_ID revision in config/pins.json must be a 40-char commit SHA (got: $MODEL_REV)"

MODEL_GB="$(jq -r --arg r "$MODEL_ID" '
  if (.models | type) == "array" then
    (.models[] | select(.repo == $r) | .approx_gb // empty)
  elif (.models | type) == "object" and (.models[$r] | type) == "object" then
    (.models[$r].approx_gb // empty)
  elif (.model | type) == "object" and (.model.repo == $r) then
    (.model.approx_gb // empty)
  else
    empty
  end
' "$PINS" | head -n 1)"
MODEL_VRAM="$(jq -r --arg r "$MODEL_ID" '
  if (.models | type) == "array" then
    (.models[] | select(.repo == $r) | .min_vram_gb // empty)
  elif (.models | type) == "object" and (.models[$r] | type) == "object" then
    (.models[$r].min_vram_gb // empty)
  elif (.model | type) == "object" and (.model.repo == $r) then
    (.model.min_vram_gb // empty)
  else
    empty
  end
' "$PINS" | head -n 1)"
MODEL_GB="${MODEL_GB:-29.6}"
MODEL_VRAM="${MODEL_VRAM:-48}"
MODEL_REVS_JSON="$(jq -nc --arg k "$MODEL_ID" --arg v "$MODEL_REV" '{($k): $v}')"

mkdir -p "$ROOT/logs"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

# Locate read-only emotion_bank without EVER creating or leaving assets/ in $ROOT
resolve_atlas_dir() {
  local cand
  for cand in \
    "${PB_ATLAS_DIR:-}" \
    "$ROOT/../west-research/atlas/emotion_bank" \
    "$HOME/west-research/atlas/emotion_bank" \
    "$ROOT/.vm_assets/emotion_bank"; do
    [ -n "$cand" ] || continue
    if [ -f "$cand/concepts_master_v1.jsonl" ] && [ -f "$cand/MANIFEST.json" ] && [ -f "$cand/presets.json" ]; then
      printf '%s' "$cand"
      return 0
    fi
  done
  return 1
}

# Strictly guard against leaving an assets/ folder in $ROOT
if [ -e "$ROOT/assets" ]; then
  die 2 "unexpected $ROOT/assets directory; emotion_bank must stay read-only in west-research and be staged only in temporary tarball"
fi

ATLAS_DIR="$(resolve_atlas_dir)" ||
  die 2 "missing read-only emotion_bank (expected ../west-research/atlas/emotion_bank or .vm_assets/emotion_bank)"
for f in concepts_master_v1.jsonl MANIFEST.json presets.json; do
  [ -f "$ATLAS_DIR/$f" ] || die 2 "missing $ATLAS_DIR/$f"
done

# Build temporary upload tarball strictly inside $T (NEVER writes into $ROOT/assets)
pack_and_verify_workspace_code() {
  local out="$1"
  local stage="$T/stage"
  local tar_extra=()
  if [ "$(uname -s)" = "Darwin" ]; then
    tar_extra=(--no-mac-metadata --no-xattrs --no-fflags)
  fi

  rm -rf "$stage"
  mkdir -p "$stage/scripts/pod" "$stage/config" "$stage/assets/emotion_bank" "$stage/src"

  cp "$ROOT/pyproject.toml" "$stage/pyproject.toml"
  cp -R "$ROOT/src/patchbay" "$stage/src/patchbay"
  find "$stage/src/patchbay" \( -name '__pycache__' -o -name '*.pyc' -o -name '.DS_Store' \) -exec rm -rf {} + 2>/dev/null || true

  cp "$ROOT/scripts/pod/boot_patchbay.sh" "$stage/scripts/pod/boot_patchbay.sh"
  cp "$ROOT/scripts/run_patchbay_pilot.py" "$stage/scripts/run_patchbay_pilot.py"
  if [ "$PHASE" = "pilot1b" ]; then
    [ -f "$ROOT/scripts/run_pilot1b_contagion.py" ] || return 1
    cp "$ROOT/scripts/run_pilot1b_contagion.py" "$stage/scripts/run_pilot1b_contagion.py"
  elif [ -f "$ROOT/scripts/run_pilot1b_contagion.py" ]; then
    cp "$ROOT/scripts/run_pilot1b_contagion.py" "$stage/scripts/run_pilot1b_contagion.py"
  fi
  if [ "$PHASE" = "pilot2" ]; then
    [ -f "$ROOT/scripts/run_pilot2_tasting_flight.py" ] || return 1
    cp "$ROOT/scripts/run_pilot2_tasting_flight.py" "$stage/scripts/run_pilot2_tasting_flight.py"
  elif [ -f "$ROOT/scripts/run_pilot2_tasting_flight.py" ]; then
    cp "$ROOT/scripts/run_pilot2_tasting_flight.py" "$stage/scripts/run_pilot2_tasting_flight.py"
  fi
  if [ "$PHASE" = "pilot3" ]; then
    [ -f "$ROOT/scripts/run_pilot3_stakes_sham_kl.py" ] || return 1
    cp "$ROOT/scripts/run_pilot3_stakes_sham_kl.py" "$stage/scripts/run_pilot3_stakes_sham_kl.py"
  elif [ -f "$ROOT/scripts/run_pilot3_stakes_sham_kl.py" ]; then
    cp "$ROOT/scripts/run_pilot3_stakes_sham_kl.py" "$stage/scripts/run_pilot3_stakes_sham_kl.py"
  fi
  if [ "$PHASE" = "pilot4" ]; then
    [ -f "$ROOT/scripts/run_pilot4_alpha_beta_heatmap.py" ] || return 1
    cp "$ROOT/scripts/run_pilot4_alpha_beta_heatmap.py" "$stage/scripts/run_pilot4_alpha_beta_heatmap.py"
  elif [ -f "$ROOT/scripts/run_pilot4_alpha_beta_heatmap.py" ]; then
    cp "$ROOT/scripts/run_pilot4_alpha_beta_heatmap.py" "$stage/scripts/run_pilot4_alpha_beta_heatmap.py"
  fi
  if [ "$PHASE" = "pilot5a" ]; then
    [ -f "$ROOT/scripts/run_pilot5a_literary_deconfound.py" ] || return 1
    [ -f "$ROOT/config/literary_register_v1.jsonl" ] || return 1
    [ -f "$ROOT/config/literary_register_manifest.json" ] || return 1
    cp "$ROOT/scripts/run_pilot5a_literary_deconfound.py" "$stage/scripts/run_pilot5a_literary_deconfound.py"
  elif [ -f "$ROOT/scripts/run_pilot5a_literary_deconfound.py" ]; then
    cp "$ROOT/scripts/run_pilot5a_literary_deconfound.py" "$stage/scripts/run_pilot5a_literary_deconfound.py"
  fi
  if [ "$PHASE" = "pilot5b" ]; then
    [ -f "$ROOT/scripts/run_pilot5b_clean_endogenous.py" ] || return 1
    cp "$ROOT/scripts/run_pilot5b_clean_endogenous.py" "$stage/scripts/run_pilot5b_clean_endogenous.py"
  elif [ -f "$ROOT/scripts/run_pilot5b_clean_endogenous.py" ]; then
    cp "$ROOT/scripts/run_pilot5b_clean_endogenous.py" "$stage/scripts/run_pilot5b_clean_endogenous.py"
  fi
  cp "$ROOT/config/pins.json" "$stage/config/pins.json"
  cp "$ROOT/config/resource_slot.json" "$stage/config/resource_slot.json"
  cp "$ROOT/config/budget.json" "$stage/config/budget.json"
  [ -f "$ROOT/config/literary_register_v1.jsonl" ] && cp "$ROOT/config/literary_register_v1.jsonl" "$stage/config/literary_register_v1.jsonl"
  [ -f "$ROOT/config/literary_register_manifest.json" ] && cp "$ROOT/config/literary_register_manifest.json" "$stage/config/literary_register_manifest.json"

  # Stage consolidated 30-axis emotion atlas read-only into $stage/assets/emotion_bank/ ONLY
  cp "$ATLAS_DIR/concepts_master_v1.jsonl" "$stage/assets/emotion_bank/concepts_master_v1.jsonl"
  cp "$ATLAS_DIR/MANIFEST.json" "$stage/assets/emotion_bank/MANIFEST.json"
  cp "$ATLAS_DIR/presets.json" "$stage/assets/emotion_bank/presets.json"

  # Stage optional verified pilot0_calibration.json or pilot4 resume files strictly inside temp tarball ($stage/assets/)
  if [ -n "$PILOT0_JSON" ]; then
    cp "$PILOT0_JSON" "$stage/assets/pilot0_calibration.json"
  fi
  if [ -n "$RESUME_MATRIX_JSON" ]; then
    [ -f "$RESUME_MATRIX_JSON" ] || return 1
    cp "$RESUME_MATRIX_JSON" "$stage/assets/pilot4_resume_matrix.json"
  fi
  if [ -n "$STAGE0_JSON" ]; then
    [ -f "$STAGE0_JSON" ] || return 1
    cp "$STAGE0_JSON" "$stage/assets/pilot4_stage0_signed_kl.json"
  fi

  ( cd "$stage" && COPYFILE_DISABLE=1 tar --numeric-owner ${tar_extra[@]+"${tar_extra[@]}"} \
      --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
      -czf "$out" \
      pyproject.toml src scripts config assets ) || return 1

  # Verify tarball members AND exact SHA-256 of staged emotion_bank (+ optional pilot0_calibration.json) directly from archive
  TAR_AUDIT="$(python3 - "$out" "$PILOT0_SHA256" "$PHASE" <<'PY'
import hashlib, json, sys, tarfile
from pathlib import Path

tgz_path = Path(sys.argv[1])
exp_p0_sha = sys.argv[2].strip()
phase = sys.argv[3].strip()
tgz_sha = hashlib.sha256(tgz_path.read_bytes()).hexdigest()

with tarfile.open(tgz_path, "r:gz") as tf:
    names = set(tf.getnames())
    required_list = [
        "pyproject.toml",
        "config/pins.json",
        "scripts/pod/boot_patchbay.sh",
        "scripts/run_patchbay_pilot.py",
        "assets/emotion_bank/concepts_master_v1.jsonl",
        "assets/emotion_bank/MANIFEST.json",
        "assets/emotion_bank/presets.json",
    ]
    if phase == "pilot1b":
        required_list.append("scripts/run_pilot1b_contagion.py")
    if phase == "pilot2":
        required_list.append("scripts/run_pilot2_tasting_flight.py")
    if phase == "pilot3":
        required_list.append("scripts/run_pilot3_stakes_sham_kl.py")
    if phase == "pilot4":
        required_list.append("scripts/run_pilot4_alpha_beta_heatmap.py")
    if phase == "pilot5a":
        required_list.extend([
            "scripts/run_pilot5a_literary_deconfound.py",
            "config/literary_register_v1.jsonl",
            "config/literary_register_manifest.json",
        ])
    if phase == "pilot5b":
        required_list.append("scripts/run_pilot5b_clean_endogenous.py")
    if exp_p0_sha:
        required_list.append("assets/pilot0_calibration.json")
    for required in required_list:
        if required not in names:
            raise SystemExit(f"tarball missing required member: {required}")

    pkg_py = sorted(n for n in names if n.startswith("src/patchbay/") and n.endswith(".py"))
    if not pkg_py:
        raise SystemExit("tarball contains no Python files under src/patchbay/")

    manifest_raw = tf.extractfile("assets/emotion_bank/MANIFEST.json").read()
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    manifest = json.loads(manifest_raw.decode("utf-8"))
    files_obj = manifest.get("files", {})
    checked = []
    for fname in ("concepts_master_v1.jsonl", "presets.json"):
        member = f"assets/emotion_bank/{fname}"
        data = tf.extractfile(member).read()
        got_sha = hashlib.sha256(data).hexdigest()
        exp_sha = None
        if isinstance(files_obj, dict):
            if fname in files_obj:
                entry = files_obj[fname]
                exp_sha = entry.get("sha256") if isinstance(entry, dict) else entry
            else:
                for k, entry in files_obj.items():
                    if isinstance(entry, dict) and (
                        entry.get("filename") == fname
                        or entry.get("path") == fname
                        or k == fname.replace(".jsonl", "").replace(".json", "")
                    ):
                        exp_sha = entry.get("sha256")
                        break
        if exp_sha:
            if got_sha != exp_sha:
                raise SystemExit(f"{member}: SHA-256 mismatch (expected {exp_sha}, got {got_sha})")
            checked.append(f"{fname}={got_sha[:12]}")

    if len(checked) < 2:
        raise SystemExit(f"MANIFEST.json did not verify both emotion_bank files (checked={checked})")

    if exp_p0_sha:
        p0_data = tf.extractfile("assets/pilot0_calibration.json").read()
        got_p0_sha = hashlib.sha256(p0_data).hexdigest()
        if got_p0_sha != exp_p0_sha:
            raise SystemExit(f"assets/pilot0_calibration.json: SHA-256 mismatch (expected {exp_p0_sha}, got {got_p0_sha})")
        checked.append(f"pilot0_calibration.json={got_p0_sha[:12]}")

    raw_jsonl = tf.extractfile("assets/emotion_bank/concepts_master_v1.jsonl").read().decode("utf-8")
    rows = [json.loads(ln) for ln in raw_jsonl.splitlines() if ln.strip()]
    axes = sorted({r["concept"] for r in rows})
    if len(axes) != 30:
        raise SystemExit(f"expected 30 axes in concepts_master_v1.jsonl, got {len(axes)}")
    if len(rows) < 600:
        raise SystemExit(f"expected >= 600 pairs in concepts_master_v1.jsonl, got {len(rows)}")

print(
    f"OK pkg_py={len(pkg_py)} axes={len(axes)} pairs={len(rows)} "
    + " ".join(checked)
    + f" MANIFEST.json={manifest_sha[:12]} tarball_sha256={tgz_sha[:12]}"
)
PY
  )" || return 1
  return 0
}

TAR_AUDIT=""
CODE_TGZ="$T/workspace_code.tgz"
pack_and_verify_workspace_code "$CODE_TGZ" || die 2 "could not pack or SHA-256-verify workspace code tarball"
CODE_BYTES="$(wc -c < "$CODE_TGZ" | tr -d ' ')"
CODE_KB="$(awk -v b="$CODE_BYTES" 'BEGIN {printf "%.1f", b / 1024.0}')"
[ "$CODE_BYTES" -lt 800000 ] || die 2 "workspace code tar is $CODE_BYTES bytes (limit 800000)"

# Re-assert no assets/ directory exists in $ROOT after staging
if [ -e "$ROOT/assets" ]; then
  die 2 "guard failed: $ROOT/assets exists after staging"
fi

live_claims() {
  local f pid name worst
  for f in "$ROOT"/logs/pod_slot.*; do
    [ -f "$f" ] || continue
    [ "$f" = "$PB_SLOTFILE" ] && [ "${NAME:-}" != "" ] && continue
    read -r pid name worst < "$f" || continue
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && printf '%s %s\n' "$name" "$worst"
  done
}

PUB="$PB_SSH_KEY.pub"
if [ -n "$OFFLINE_PRICE" ]; then
  PUBKEY="ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOFFLINEDRYRUNKEYPLACEHOLDER0000000000000000 offline-dry-run"
  FPR="SHA256:0000000000000000000000000000000000000000000"
else
  [ -f "$PB_SSH_KEY" ] && [ -f "$PUB" ] || die 2 "SSH key missing ($PB_SSH_KEY)"
  PUBKEY="$(cat "$PUB")"
  FPR="$(ssh-keygen -lf "$PUB" | cut -d' ' -f2)"
fi

build_create() {
  local pod_name="$1"
  local life_s="$((LIFETIME_MIN * 60))"
  # Pass PB_LIFETIME_S for dedicated patchbay-reaper.timer (pb-* pods, +240s grace).
  ENVJSON="$(jq -n \
    --arg mode "$PHASE" \
    --arg life "$life_s" \
    --arg pk "$PUBKEY" \
    --arg fpr "$FPR" \
    --arg models "$MODEL_ID" \
    --arg revs "$MODEL_REVS_JSON" \
    --arg hf_home "/models/hf_cache" \
    '{PB_MODE: $mode, PB_LIFETIME_S: $life, PUBLIC_KEY: $pk, PB_SSH_KEY_FPR: $fpr, PB_MODELS: $models, PB_MODEL_REVS_JSON: $revs, PB_HF_HOME: $hf_home}')"
  jq -n --arg name "$pod_name" --arg image "$IMAGE" --arg gpu "$GPU_ID" --argjson disk "$DISK_GB" \
    --rawfile boot "$BOOT" --argjson env "$ENVJSON" --argjson dcs "${DCJSON:-[]}" \
    '{name: $name, image: $image, cloud: "SECURE",
      gpu: {id: $gpu, count: 1, minCudaVersion: "12.4"},
      ports: ["22/tcp"], disk: $disk, startSsh: false, startJupyter: false,
      entrypoint: ["/bin/bash", "-c"], cmd: [$boot], env: $env}
     + (if ($dcs | length) > 0 then {dataCenterIds: $dcs} else {} end)' > "$T/create.json"
}

DCJSON="[]"
DC_SHOW="any (scheduler chooses)"
STOCK="offline-dry-run"
N_PB="0"

if [ -n "$OFFLINE_PRICE" ]; then
  [[ "$OFFLINE_PRICE" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v p="$OFFLINE_PRICE" 'BEGIN {exit !(p > 0)}' ||
    die 2 "--offline-price must be a positive number"
  PRICE="$OFFLINE_PRICE"
  DC_SHOW="offline-dry-run (--dc $DC)"
else
  if command -v security >/dev/null 2>&1; then
    RP_KEY="$(security find-generic-password -s "$KEYCHAIN_SERVICE" -a "${USER:-$(id -un)}" -w 2>/dev/null)" ||
      die 2 "no write key in macOS Keychain (service $KEYCHAIN_SERVICE)"
  elif [ -r "$KEY_FILE" ]; then
    RP_KEY="$(tr -d '\r\n' < "$KEY_FILE")"
  else
    die 2 "no macOS Keychain and cannot read $KEY_FILE"
  fi
  [ -n "$RP_KEY" ] || die 2 "write key is empty"

  rp() {
    local m="$1" p="$2" out="$3" body="${4:-}" code
    if [ -n "$body" ]; then
      code="$(printf 'Authorization: Bearer %s\n' "$RP_KEY" | curl -q -sS --proto '=https' --tlsv1.2 \
        --connect-timeout 10 --max-time 60 -o "$out" -w '%{http_code}' -X "$m" -H @- \
        -H 'Content-Type: application/json' --data-binary @"$body" "$API$p" 2>/dev/null)"
    else
      code="$(printf 'Authorization: Bearer %s\n' "$RP_KEY" | curl -q -sS --proto '=https' --tlsv1.2 \
        --connect-timeout 10 --max-time 60 -o "$out" -w '%{http_code}' -X "$m" -H @- "$API$p" 2>/dev/null)"
    fi
    printf '%s' "${code:-000}"
  }
  rp_get() {
    local code i
    for i in 1 2 3; do
      code="$(rp GET "$1" "$2")"
      case "$code" in 000|429|5??) sleep 3 ;; *) break ;; esac
    done
    printf '%s' "$code"
  }
  our_pods() {
    local code known
    code="$(rp_get /pods "$T/pods.json")"
    [ "$code" = 200 ] || { printf 'ERR'; return; }
    known="$(live_claims | cut -d' ' -f1 | jq -R . | jq -s .)"
    jq --arg pfx "$PB_POD_PREFIX" --argjson k "$known" \
      '[(.pods // .)[] | select((.status // "") != "TERMINATED") | select((.name // "") | startswith($pfx)) | select(.name as $n | $k | index($n) | not)] | length' \
      "$T/pods.json"
  }

  if [ "$DC" != any ]; then
    code="$(rp_get "/catalog/datacenters?include=GPU_AVAILABILITY" "$T/dcs.json")"
    [ "$code" = 200 ] || die 3 "data center catalog: HTTP $code"
    STOCKED="$(jq -c --arg g "$GPU_ID" '[(.dataCenters // .)[] | select([(.gpuAvailability // [])[] | .id] | index($g)) | {id, region}]' "$T/dcs.json")"
    if [ "$DC" = us ]; then
      DCJSON="$(printf '%s' "$STOCKED" | jq -c '[.[] | select(.region == "NORTH_AMERICA") | .id] | sort')"
    else
      DCJSON="$(printf '%s' "$DC" | jq -R -c 'split(",")')"
    fi
    [ "$(printf '%s' "$DCJSON" | jq 'length')" -gt 0 ] || die 3 "no DC in --dc $DC lists $GPU_ID; try --dc any"
    DC_SHOW="$(printf '%s' "$DCJSON" | jq -r 'join(", ")') (--dc $DC)"
  fi

  code="$(rp_get "/catalog/gpus?include=AVAILABILITY&product=POD" "$T/gpus.json")"
  [ "$code" = 200 ] || die 3 "GPU catalog: HTTP $code"
  PRICE="$(jq -r --arg g "$GPU_ID" '[(if type=="array" then . else (.gpus // .data // .items) end)[] | select(.id == $g)][0].price.secure // empty' "$T/gpus.json")"
  STOCK="$(jq -r --arg g "$GPU_ID" '[(if type=="array" then . else (.gpus // .data // .items) end)[] | select(.id == $g)][0].availability // "?"' "$T/gpus.json")"
  [[ "$PRICE" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v p="$PRICE" 'BEGIN {exit !(p > 0)}' ||
    die 3 "no Secure Cloud price for \"$GPU_ID\""
  N_PB="$(our_pods)"
  [ "$N_PB" = ERR ] && die 3 "could not list pods; not launching"
fi

build_create "${PB_POD_PREFIX}$(date -u +%Y%m%dT%H%M%SZ)-0000"
CREATE_BYTES="$(wc -c < "$T/create.json" | tr -d ' ')"
[ "$CREATE_BYTES" -lt 100000 ] || die 2 "create request is $CREATE_BYTES bytes (limit 100000)"

# Worst-case cost includes full lifetime + pull allowance + 240s exfil grace + container disk
WORST="$(awk -v p="$PRICE" -v l="$LIFETIME_MIN" -v a="$PULL_ALLOWANCE_MIN" -v g="$EXFIL_GRACE_S" -v d="$DISK_GB" \
  'BEGIN { h = (l + a + g / 60.0) / 60.0; c = p * h + d * 0.10 / 730.0 * h; printf "%.2f", int(c * 100 + 0.999999) / 100 }')"

GPU_COMMITTED="0.00"
if [ -f "$LEDGER" ]; then
  GPU_COMMITTED="$(awk -F'\t' 'NR > 1 && NF >= 3 { s += ($5 == "closed" && $4 != "" ? $4 : $3) } END { printf "%.2f", s + 0 }' "$LEDGER")"
fi
API_COMMITTED="0.00"
if [ -f "$API_LEDGER" ]; then
  API_COMMITTED="$(awk -F'\t' 'NR > 1 && NF >= 4 { s += $4 } END { printf "%.2f", s + 0 }' "$API_LEDGER")"
fi
RESERVED="$(live_claims | awk '{s += $2} END {printf "%.2f", s + 0}')"
COMMITTED="$(awk -v g="$GPU_COMMITTED" -v a="$API_COMMITTED" -v r="$RESERVED" 'BEGIN {printf "%.2f", g + a + r}')"
AFTER="$(awk -v a="$COMMITTED" -v b="$WORST" 'BEGIN {printf "%.2f", a + b}')"
REMAINING_AFTER="$(awk -v cap="$BUDGET_USD" -v after="$AFTER" 'BEGIN {printf "%.2f", cap - after}')"

say "Patchbay ${PHASE} Launch Plan (1x ${GPU_ID}, Qwen/Qwen3-14B)"
say "  model:          $MODEL_ID @ ${MODEL_REV:0:12} (est. ${MODEL_GB} GB in /models/hf_cache, min VRAM >= ${MODEL_VRAM} GB)"
if [ "$PHASE" = "pilot4" ]; then
  say "  pilot opts:     phase=$PHASE roster=$ROSTER shard=$SHARD_INDEX/$NUM_SHARDS chunk=$CELL_CHUNK_SIZE n_games_per_cell=$N_STAGE_B max_batch_size=$MAX_BATCH_SIZE max_new_tokens=$MAX_NEW_TOKENS dtype=$DTYPE seed=$SEED"
elif [ "$PHASE" = "pilot5a" ]; then
  say "  pilot opts:     phase=$PHASE n_games_per_cell=$N_STAGE_B max_batch_size=$MAX_BATCH_SIZE max_new_tokens=$MAX_NEW_TOKENS dtype=$DTYPE seed=$SEED"
elif [ "$PHASE" = "pilot5b" ]; then
  say "  pilot opts:     phase=$PHASE n_games_per_arm=$N_STAGE_B max_batch_size=$MAX_BATCH_SIZE max_new_tokens=$MAX_NEW_TOKENS dtype=$DTYPE seed=$SEED"
elif [ "$PHASE" = "pilot3" ]; then
  say "  pilot opts:     phase=$PHASE max_new_tokens=$MAX_NEW_TOKENS n_stage_a=$N_STAGE_A n_stage_b=$N_STAGE_B dtype=$DTYPE seed=$SEED"
elif [ "$PHASE" = "pilot2" ]; then
  say "  pilot opts:     phase=$PHASE max_new_tokens=$MAX_NEW_TOKENS n_stage_a=$N_STAGE_A n_stage_b=$N_STAGE_B top_k_promote=$TOP_K_PROMOTE doses=$DOSES agent_dial_alpha=$AGENT_DIAL_ALPHA save_bank_npz=$SAVE_BANK_NPZ dtype=$DTYPE seed=$SEED"
elif [ "$PHASE" = "pilot1b" ]; then
  say "  pilot opts:     phase=$PHASE max_new_tokens=$MAX_NEW_TOKENS n_single=$N_SINGLE n_cascade=$N_CASCADE n_twohop=$N_TWOHOP agent_dial_alpha=$AGENT_DIAL_ALPHA dtype=$DTYPE seed=$SEED"
else
  say "  pilot opts:     phase=$PHASE max_new_tokens=$MAX_NEW_TOKENS n_pilot0_games=$N_PILOT0_GAMES n_openloop=$N_OPENLOOP n_pilot1_games=$N_PILOT1_GAMES dtype=$DTYPE seed=$SEED"
fi
if [ -n "$PILOT0_JSON" ]; then
  say "  pilot0-json:    $PILOT0_JSON (sha256=${PILOT0_SHA256:0:12}, staged as assets/pilot0_calibration.json in temp tarball)"
fi
say "  atlas source:   $ATLAS_DIR (staged read-only in temp tarball; \$ROOT/assets absent)"
say "  tarball audit:  $TAR_AUDIT"
say "  GPU:            $GPU_ID, Secure Cloud, \$$PRICE/hr (stock: $STOCK)"
say "  data centers:   $DC_SHOW"
say "  image:          $IMAGE"
say "  pod prefix:     $PB_POD_PREFIX (guarded 24/7 by dedicated patchbay-reaper.timer via pb-* + PB_LIFETIME_S)"
say "  azure exfil:    $AZ_ACCOUNT/$AZ_CONTAINER/$AZ_PREFIX/runs/${PHASE}_<stamp>/ (sync every ${SYNC_INTERVAL_S}s, +${EXFIL_GRACE_S}s exfil grace)"
say "  pod log dir:    /var/log/pb"
say "  lifetime:       $LIFETIME_MIN min ($((LIFETIME_MIN * 60))s + $PULL_ALLOWANCE_MIN min pull allowance + ${EXFIL_GRACE_S}s exfil grace)"
say "  container disk: $DISK_GB GB (HF_HOME=/models/hf_cache)"
say "  create payload: $CREATE_BYTES bytes (limit 100000)"
say "  code tarball:   $CODE_BYTES bytes (${CODE_KB} KB; SSH upload, limit 800000)"
if [ "$PHASE" = "pilot4" ]; then
  say "  worst case:     \$$WORST (per-run ceiling: \$$MAX_WORST_USD; expected actual ~\$0.22-\$0.40)"
elif [ "$PHASE" = "pilot3" ]; then
  say "  worst case:     \$$WORST (per-run ceiling: \$$MAX_WORST_USD; expected actual ~\$0.25-\$0.45)"
elif [ "$PHASE" = "pilot2" ]; then
  say "  worst case:     \$$WORST (per-run ceiling: \$$MAX_WORST_USD; expected actual ~\$0.25-\$0.45)"
elif [ "$PHASE" = "pilot1b" ]; then
  say "  worst case:     \$$WORST (per-run ceiling: \$$MAX_WORST_USD; expected actual ~\$0.20-\$0.40)"
elif [ "$PHASE" = "pilot1" ]; then
  say "  worst case:     \$$WORST (per-run ceiling: \$$MAX_WORST_USD; expected actual ~\$0.15-\$0.35)"
else
  say "  worst case:     \$$WORST (per-run ceiling: \$$MAX_WORST_USD; expected actual ~\$0.75-\$1.20)"
fi
say "  budget cap:     \$$COMMITTED used + \$$WORST = \$$AFTER of \$$BUDGET_USD (headroom after: \$$REMAINING_AFTER)"
say "  slot / port:    slot $SLOT (tunnel 127.0.0.1:$PB_TUNNEL_PORT -> pod 127.0.0.1:8000)"
say "  pb- pods now:   $N_PB (allowed parallel: $ALLOW_PARALLEL_PB)"

[ "$N_PB" -le "$ALLOW_PARALLEL_PB" ] || die 4 "REFUSED: unaccounted ${PB_POD_PREFIX} pods ($N_PB active > allowed $ALLOW_PARALLEL_PB)"
awk -v w="$WORST" -v m="$MAX_WORST_USD" 'BEGIN {exit !(w <= m + 1e-9)}' ||
  die 4 "REFUSED: worst-case \$$WORST exceeds per-run ceiling \$$MAX_WORST_USD"
awk -v a="$AFTER" -v b="$BUDGET_USD" 'BEGIN {exit !(a <= b + 1e-9)}' ||
  die 4 "REFUSED: worst-case total \$$AFTER exceeds hard project budget cap \$$BUDGET_USD (config/budget.json)"

if [ "$DRY_RUN_LOCAL" = 1 ] || [ -z "$CONFIRM" ]; then
  say ""
  if [ "$DRY_RUN_LOCAL" = 1 ]; then
    say "Local dry-run PASSED (bash -n clean, pb-/19100 slot verified, 30-axis atlas tarball SHA-256 verified, \$ROOT/assets absent, budget guard <= \$$BUDGET_USD ok, 0 network calls)."
  else
    say "Live dry-run PASSED: nothing created. To launch, add:  --confirm-cost $WORST"
  fi
  exit 0
fi

awk -v w="$WORST" -v c="$CONFIRM" 'BEGIN {exit !(w <= c + 1e-9)}' ||
  die 4 "REFUSED: worst-case cost \$$WORST exceeds authorized --confirm-cost \$$CONFIRM"
awk -v c="$CONFIRM" -v m="$MAX_WORST_USD" 'BEGIN {exit !(c <= m + 1e-9)}' ||
  die 4 "REFUSED: --confirm-cost \$$CONFIRM exceeds per-run ceiling \$$MAX_WORST_USD"

# Default to Azure control VM detached dispatch on Darwin for laptop-offline safety & live VM logs
if [ "$EXEC_MODE" = "auto" ]; then
  if [ "$(uname -s)" = "Darwin" ]; then
    EXEC_MODE="remote"
  else
    EXEC_MODE="local"
  fi
fi

STAMP="${STAMP_OVERRIDE:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_PREFIX="${AZ_PREFIX}/runs/${PHASE}_${STAMP}"

# ============================================================================
# Remote Control-VM Detached Dispatch Path (0s laptop wait, laptop-offline safe)
# ============================================================================
if [ "$EXEC_MODE" = "remote" ]; then
  command -v az >/dev/null 2>&1 || die 2 "az CLI required for remote VM dispatch (or pass --local)"
  VM_IP="${PB_CONTROL_IP:-$(az vm list-ip-addresses -g "$RG" -n "$VM_NAME" --query '[0].virtualMachine.network.publicIpAddresses[0].ipAddress' -o tsv)}"
  [ -n "$VM_IP" ] || die 2 "could not resolve public IP for $VM_NAME in $RG"
  VM_SSH_OPTS=(-i "$VM_SSH_KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12)

  say ""
  if [ "$SKIP_VM_SYNC" = 0 ]; then
    say "1/2 Syncing patchbay code, ledger & read-only 30-axis atlas to $VM_NAME ($VM_IP)..."
    rsync -az \
      -e "ssh ${VM_SSH_OPTS[*]}" \
      --exclude='__pycache__' \
      --exclude='*.pyc' \
      --exclude='.DS_Store' \
      --include='/pyproject.toml' \
      --include='/src/***' \
      --include='/config/***' \
      --include='/scripts/***' \
      --exclude='*' \
      "$ROOT/" "${VM_USER}@${VM_IP}:~/patchbay/" || die 5 "rsync code to $VM_NAME failed"

    ssh "${VM_SSH_OPTS[@]}" "${VM_USER}@${VM_IP}" "mkdir -p ~/patchbay/.vm_assets/emotion_bank ~/patchbay/logs" ||
      die 5 "mkdir on $VM_NAME failed"
    for f in concepts_master_v1.jsonl MANIFEST.json presets.json; do
      rsync -az -e "ssh ${VM_SSH_OPTS[*]}" "$ATLAS_DIR/$f" "${VM_USER}@${VM_IP}:~/patchbay/.vm_assets/emotion_bank/$f" ||
        die 5 "rsync emotion_bank/$f to $VM_NAME failed"
    done
    if [ -n "$PILOT0_JSON" ]; then
      rsync -az -e "ssh ${VM_SSH_OPTS[*]}" "$PILOT0_JSON" "${VM_USER}@${VM_IP}:~/patchbay/.vm_assets/pilot0_calibration.json" ||
        die 5 "rsync pilot0_calibration.json to $VM_NAME failed"
    else
      ssh "${VM_SSH_OPTS[@]}" "${VM_USER}@${VM_IP}" "rm -f ~/patchbay/.vm_assets/pilot0_calibration.json" || true
    fi
    if [ -n "$RESUME_MATRIX_JSON" ]; then
      rsync -az -e "ssh ${VM_SSH_OPTS[*]}" "$RESUME_MATRIX_JSON" "${VM_USER}@${VM_IP}:~/patchbay/.vm_assets/pilot4_resume_matrix.json" ||
        die 5 "rsync resume_matrix_json to $VM_NAME failed"
    else
      ssh "${VM_SSH_OPTS[@]}" "${VM_USER}@${VM_IP}" "rm -f ~/patchbay/.vm_assets/pilot4_resume_matrix.json" || true
    fi
    if [ -n "$STAGE0_JSON" ]; then
      rsync -az -e "ssh ${VM_SSH_OPTS[*]}" "$STAGE0_JSON" "${VM_USER}@${VM_IP}:~/patchbay/.vm_assets/pilot4_stage0_signed_kl.json" ||
        die 5 "rsync stage0_json to $VM_NAME failed"
    else
      ssh "${VM_SSH_OPTS[@]}" "${VM_USER}@${VM_IP}" "rm -f ~/patchbay/.vm_assets/pilot4_stage0_signed_kl.json" || true
    fi
    [ -f "$LEDGER" ] && rsync -az -e "ssh ${VM_SSH_OPTS[*]}" "$LEDGER" "${VM_USER}@${VM_IP}:~/patchbay/logs/budget.tsv" || true
    [ -f "$API_LEDGER" ] && rsync -az -e "ssh ${VM_SSH_OPTS[*]}" "$API_LEDGER" "${VM_USER}@${VM_IP}:~/patchbay/logs/api_spend.tsv" || true
  else
    say "1/2 Reusing synced code & .vm_assets on $VM_NAME ($VM_IP) (--skip-vm-sync)..."
  fi

  REMOTE_LOG="logs/remote_launch_${STAMP}.log"
  UNIT_NAME="patchbay-${PHASE}-${STAMP}"
  VM_CMD="bash scripts/launch_patchbay.sh --local --mode $(printf '%q' "$PHASE") --stamp $(printf '%q' "$STAMP") --confirm-cost $(printf '%q' "$CONFIRM") --max-worst-usd $(printf '%q' "$MAX_WORST_USD") --gpu-id $(printf '%q' "$GPU_ID") --lifetime-min $(printf '%q' "$LIFETIME_MIN") --disk-gb $(printf '%q' "$DISK_GB") --dc $(printf '%q' "$DC") --max-new-tokens $(printf '%q' "$MAX_NEW_TOKENS") --n-pilot0-games $(printf '%q' "$N_PILOT0_GAMES") --n-openloop $(printf '%q' "$N_OPENLOOP") --n-pilot1-games $(printf '%q' "$N_PILOT1_GAMES") --n-single $(printf '%q' "$N_SINGLE") --n-cascade $(printf '%q' "$N_CASCADE") --n-twohop $(printf '%q' "$N_TWOHOP") --n-stage-a $(printf '%q' "$N_STAGE_A") --n-stage-b $(printf '%q' "$N_STAGE_B") --top-k-promote $(printf '%q' "$TOP_K_PROMOTE") --doses $(printf '%q' "$DOSES") --agent-dial-alpha $(printf '%q' "$AGENT_DIAL_ALPHA") --dtype $(printf '%q' "$DTYPE") --seed $(printf '%q' "$SEED") --sync-interval-s $(printf '%q' "$SYNC_INTERVAL_S") --slot $(printf '%q' "$SLOT") --allow-parallel-pb $(printf '%q' "$ALLOW_PARALLEL_PB") --az-account $(printf '%q' "$AZ_ACCOUNT") --az-container $(printf '%q' "$AZ_CONTAINER") --az-prefix $(printf '%q' "$AZ_PREFIX")"
  [ "$SAVE_BANK_NPZ" = "0" ] && VM_CMD="$VM_CMD --no-save-bank-npz"
  [ -n "$PILOT0_JSON" ] && VM_CMD="$VM_CMD --pilot0-json .vm_assets/pilot0_calibration.json"
  [ "$PHASE" = "pilot4" ] && VM_CMD="$VM_CMD --roster $(printf '%q' "$ROSTER") --max-batch-size $(printf '%q' "$MAX_BATCH_SIZE") --shard-index $(printf '%q' "$SHARD_INDEX") --num-shards $(printf '%q' "$NUM_SHARDS") --cell-chunk-size $(printf '%q' "$CELL_CHUNK_SIZE")"
  if [ "$PHASE" = "pilot5a" ] || [ "$PHASE" = "pilot5b" ]; then
    VM_CMD="$VM_CMD --max-batch-size $(printf '%q' "$MAX_BATCH_SIZE")"
  fi
  [ -n "$RESUME_MATRIX_JSON" ] && VM_CMD="$VM_CMD --resume-matrix-json .vm_assets/pilot4_resume_matrix.json"
  [ -n "$STAGE0_JSON" ] && VM_CMD="$VM_CMD --stage0-json .vm_assets/pilot4_stage0_signed_kl.json"
  [ "$BY_TAG" = 1 ] && VM_CMD="$VM_CMD --image-by-tag"

  say "2/2 Dispatching detached systemd unit $UNIT_NAME on $VM_NAME ($REMOTE_LOG)..."
  ssh "${VM_SSH_OPTS[@]}" "${VM_USER}@${VM_IP}" \
    "az login --identity --output none >/dev/null 2>&1 && \
     sudo systemd-run --unit='${UNIT_NAME}' --uid='${VM_USER}' --gid='${VM_USER}' \
       --working-directory=/home/${VM_USER}/patchbay \
       --property=StandardOutput=append:/home/${VM_USER}/patchbay/${REMOTE_LOG} \
       --property=StandardError=append:/home/${VM_USER}/patchbay/${REMOTE_LOG} \
       /bin/bash -lc $(printf '%q' "$VM_CMD") >/dev/null && \
     { sleep 3; head -n 30 ~/patchbay/${REMOTE_LOG} || true; }" || die 5 "systemd-run dispatch failed on $VM_NAME"

  say ""
  say "DISPATCHED_OK"
  say "RUN_PREFIX=${RUN_PREFIX}"
  say "STAMP=${STAMP}"
  say "VM_LOG=${REMOTE_LOG}"
  say "REAPER_PREFIX=patchbay"
  exit 0
fi

# ============================================================================
# Local / On-VM Supervisor Path (live launch, autonomous exfil & guaranteed teardown)
# ============================================================================
command -v az >/dev/null 2>&1 || die 6 "az CLI required for Azure Blob exfiltration"

RAND="$(od -An -N2 -tx1 /dev/urandom | tr -d ' \n')"
NAME="${PB_POD_PREFIX}${STAMP}-${RAND}"
DETAILS="$ROOT/logs/launch_${NAME}.details"
BOOTLOG="$ROOT/logs/launch_${NAME}.bootlog"
: > "$DETAILS"
detail() { printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*" >> "$DETAILS"; }

POD_ID=""; CREATE_SENT=0; TORN=0; CREATE_T=0; GONE=0
DEADLINE=0; SSH_HOST=""; SSH_PORT=""; KNOWN_HOSTS=""

teardown() {
  [ "$TORN" = 1 ] && return
  TORN=1
  trap '' INT TERM HUP
  say ""
  say "Teardown ($NAME)"
  if [ -z "$POD_ID" ] && [ "$CREATE_SENT" = 1 ]; then
    local j
    for j in 1 2 3 4 5 6; do
      if [ "$(rp_get /pods "$T/pods.json")" = 200 ]; then
        POD_ID="$(jq -r --arg n "$NAME" '[(.pods // .)[] | select(.name == $n)][0].id // empty' "$T/pods.json")"
      fi
      [ -n "$POD_ID" ] && break
      sleep 10
    done
  fi
  if [ -n "$POD_ID" ]; then
    local i code
    for i in 1 2 3 4 5 6; do
      code="$(rp DELETE "/pods/$POD_ID" "$T/del.json")"
      detail "DELETE try $i: HTTP $code"
      code="$(rp_get "/pods/$POD_ID" "$T/pod.json")"
      if [ "$code" = 404 ] || [ "$(jq -r '.status // empty' "$T/pod.json" 2>/dev/null)" = TERMINATED ]; then GONE=1; break; fi
      sleep $((i * 5))
    done
  elif [ "$CREATE_SENT" = 1 ]; then
    GONE=1
  fi
  local left; left="$(our_pods)"
  if [ -n "$POD_ID" ]; then
    local now charged status
    now="$(date +%s)"
    charged="$(awk -v p="$PRICE" -v s="$(( now - CREATE_T ))" 'BEGIN {printf "%.2f", int(p * s / 3600 * 100 + 0.999999) / 100}')"
    status=closed; [ "$GONE" = 1 ] || status=UNCONFIRMED
    if command -v flock >/dev/null 2>&1; then
      (
        flock -x 9
        [ -f "$LEDGER" ] || printf 'utc\tpod_name\tworst_usd\testimate_usd\tstatus\n' > "$LEDGER"
        printf '%s\t%s\t%s\t%s\t%s\n' "$STAMP" "$NAME" "$WORST" "$charged" "$status" >> "$LEDGER"
      ) 9>"${LEDGER}.lock"
    else
      [ -f "$LEDGER" ] || printf 'utc\tpod_name\tworst_usd\testimate_usd\tstatus\n' > "$LEDGER"
      printf '%s\t%s\t%s\t%s\t%s\n' "$STAMP" "$NAME" "$WORST" "$charged" "$status" >> "$LEDGER"
    fi
    printf '  BUDGET_ROW: %s\t%s\t%s\t%s\t%s\n' "$STAMP" "$NAME" "$WORST" "$charged" "$status"
    say "  estimated cost: \$$charged (status=$status)"
  fi
  rm -f "$PB_SESSION" "$PB_STOPFILE" "$PB_SLOTFILE"
  rm -rf "$T"
  if [ "$GONE" = 1 ] && [ "$left" -le "$ALLOW_PARALLEL_PB" ]; then
    say "  pod deleted; unaccounted ${PB_POD_PREFIX} pods left: $left"
  else
    say "  WARNING: could not confirm pod deletion (${PB_POD_PREFIX} pods left: $left). Check RunPod console!"
    exit 9
  fi
}
trap teardown EXIT
trap 'say "(interrupted)"; exit 130' INT TERM HUP
printf '%s %s %s\n' "$$" "$NAME" "$WORST" > "$PB_SLOTFILE"

build_create "$NAME"
say ""
say "Creating pod $NAME (once; never retried; run_prefix=$RUN_PREFIX)"
CREATE_SENT=1
CREATE_T="$(date +%s)"
DEADLINE=$(( CREATE_T + LIFETIME_MIN * 60 ))
code="$(rp POST /pods "$T/created.json" "$T/create.json")"
case "$code" in
  201|200) POD_ID="$(jq -r '.id // empty' "$T/created.json")"; [ -n "$POD_ID" ] || die 5 "no pod ID in reply" ;;
  *) die 5 "POST /pods failed (HTTP $code); teardown will check for orphan pod" ;;
esac
detail "pod id $POD_ID"
say "  created; waiting for RUNNING + SSH"

past_deadline() { [ "$(date +%s)" -ge "$DEADLINE" ]; }
while :; do
  past_deadline && die 6 "lifetime reached while waiting for pod"
  code="$(rp_get "/pods/$POD_ID" "$T/pod.json")"
  if [ "$code" = 200 ]; then
    st="$(jq -r '.status // "?"' "$T/pod.json")"
    case "$st" in EXITED|ERROR|TERMINATED) die 6 "pod is $st" ;; esac
    hp="$(jq -r '(.ssh.direct // empty | "\(.host) \(.port)"), ((.runtime.ports // [])[] | select(.private == 22) | "\(.ip) \(.public)")' "$T/pod.json" 2>/dev/null | head -1)"
    if [ "$st" = RUNNING ] && [ -n "$hp" ]; then SSH_HOST="${hp% *}"; SSH_PORT="${hp#* }"; break; fi
  fi
  sleep 10
done

fetch_log() {
  printf 'Authorization: Bearer %s\n' "$RP_KEY" | curl -q -sS --proto '=https' --tlsv1.2 \
    --connect-timeout 10 --max-time 10 -o "$T/sse.txt" -H @- -H 'Accept: text/event-stream' \
    "$API/pods/$POD_ID/logs?source=container&tail=5000" 2>/dev/null
  grep '^data:' "$T/sse.txt" 2>/dev/null | sed 's/^data: *//' | jq -r '.line // empty' 2>/dev/null > "$T/log.txt"
  [ -s "$T/log.txt" ] && cp "$T/log.txt" "$BOOTLOG"
  return 0
}
marker() { grep -F "[pb-boot] $1" "$BOOTLOG" 2>/dev/null | tail -1; }

HK=""
while :; do
  past_deadline && die 6 "lifetime reached waiting for SSH host key"
  fetch_log
  f="$(marker "BOOT_FAILED")"; [ -n "$f" ] && die 6 "boot failed: ${f#*BOOT_FAILED }"
  HK="$(marker "SSH_HOST_KEY ssh-ed25519 " | sed 's/.*SSH_HOST_KEY //')"
  [ -n "$HK" ] && [ -n "$(marker SSH_READY)" ] && break
  sleep 10
done
KNOWN_HOSTS="$ROOT/logs/known_hosts_${NAME}"
printf '[%s]:%s %s\n' "$SSH_HOST" "$SSH_PORT" "$HK" > "$KNOWN_HOSTS"
{
  printf 'POD_ID=%q\nPOD_NAME=%q\nMODE=%q\nRUN_PREFIX=%q\nMODELS=%q\n' "$POD_ID" "$NAME" "$PHASE" "$RUN_PREFIX" "$MODEL_ID"
  printf 'SSH_HOST=%q\nSSH_PORT=%q\nKNOWN_HOSTS=%q\n' "$SSH_HOST" "$SSH_PORT" "$KNOWN_HOSTS"
} > "$PB_SESSION"
say "  SSH ready and host key pinned"

while :; do
  past_deadline && die 6 "lifetime reached waiting for weights"
  fetch_log
  f="$(marker "BOOT_FAILED")"; [ -n "$f" ] && die 6 "boot failed: ${f#*BOOT_FAILED }"
  [ -n "$(marker PILOT_READY_FOR_SSH)" ] && break
  sleep 15
done
WEIGHT_LINE="$(marker "WEIGHTS_OK")"
DISK_LINE="$(marker "DISK:")"
[ -n "$DISK_LINE" ] && say "  pod disk: ${DISK_LINE#*[pb-boot] }"
say "  weights verified & ready (${WEIGHT_LINE#*[pb-boot] }); uploading workspace code ($CODE_BYTES bytes) to /workspace"
pb_ssh "mkdir -p /workspace /workspace/results && tar -xzf - -C /workspace" < "$CODE_TGZ" ||
  die 6 "failed to upload workspace_code.tgz to pod"

SAS_EXP_UTC="$(python3 - "$LIFETIME_MIN" <<'PY'
import datetime, sys
mins = int(sys.argv[1]) + 45
print((datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=mins)).strftime("%Y-%m-%dT%H:%M:%SZ"))
PY
)"
AZ_SAS="$(az storage container generate-sas --account-name "$AZ_ACCOUNT" --name "$AZ_CONTAINER" \
  --permissions cw --expiry "$SAS_EXP_UTC" --auth-mode login --as-user -o tsv 2>/dev/null)" ||
  die 6 "failed to mint Azure User Delegation SAS"

pb_ssh "cat > /run/pb/exfil_env && chmod 600 /run/pb/exfil_env" <<EOF
EXFIL_CONTAINER_URL="https://${AZ_ACCOUNT}.blob.core.windows.net/${AZ_CONTAINER}"
EXFIL_SAS="${AZ_SAS}"
EXFIL_PREFIX="${RUN_PREFIX}"
EXFIL_OUT_DIR="/workspace/results"
PB_PHASE="${PHASE}"
PB_MODEL="${MODEL_ID}"
PB_PILOT0_JSON="${PILOT0_JSON:+assets/pilot0_calibration.json}"
PB_PILOT0_SHA256="${PILOT0_SHA256}"
PB_MAX_NEW_TOKENS="${MAX_NEW_TOKENS}"
PB_N_PILOT0_GAMES="${N_PILOT0_GAMES}"
PB_N_OPENLOOP="${N_OPENLOOP}"
PB_N_PILOT1_GAMES="${N_PILOT1_GAMES}"
PB_N_SINGLE="${N_SINGLE}"
PB_N_CASCADE="${N_CASCADE}"
PB_N_TWOHOP="${N_TWOHOP}"
PB_N_STAGE_A="${N_STAGE_A}"
PB_N_STAGE_B="${N_STAGE_B}"
PB_TOP_K_PROMOTE="${TOP_K_PROMOTE}"
PB_DOSES="${DOSES}"
PB_SAVE_BANK_NPZ="${SAVE_BANK_NPZ}"
PB_AGENT_DIAL_ALPHA="${AGENT_DIAL_ALPHA}"
PB_ROSTER="${ROSTER}"
PB_MAX_BATCH_SIZE="${MAX_BATCH_SIZE}"
PB_SHARD_INDEX="${SHARD_INDEX}"
PB_NUM_SHARDS="${NUM_SHARDS}"
PB_CELL_CHUNK_SIZE="${CELL_CHUNK_SIZE}"
PB_RESUME_MATRIX_JSON="${RESUME_MATRIX_JSON:+assets/pilot4_resume_matrix.json}"
PB_STAGE0_JSON="${STAGE0_JSON:+assets/pilot4_stage0_signed_kl.json}"
PB_DTYPE="${DTYPE}"
PB_SEED="${SEED}"
PB_SYNC_INTERVAL_S="${SYNC_INTERVAL_S}"
EOF

say "  launching autonomous Patchbay ${PHASE} runner with Azure Blob exfil -> $RUN_PREFIX"
pb_ssh "chmod +x /workspace/scripts/pod/boot_patchbay.sh && \
  setsid -f /workspace/scripts/pod/boot_patchbay.sh --run-exfil \
    /workspace/scripts/pod/boot_patchbay.sh --pilot-suite </dev/null >/dev/null 2>&1" ||
  die 6 "failed to launch autonomous Patchbay pilot exfil runner on pod"

say "  autonomous Patchbay ${PHASE} runner active; waiting for pod self-delete or deadline (+${EXFIL_GRACE_S}s exfil grace)"
EXFIL_DEADLINE=$(( DEADLINE + EXFIL_GRACE_S ))
while :; do
  [ "$(date +%s)" -ge "$EXFIL_DEADLINE" ] && { say "  lifetime + ${EXFIL_GRACE_S}s exfil grace reached"; break; }
  code="$(rp_get "/pods/$POD_ID" "$T/pod.json")"
  if [ "$code" = 404 ] || [ "$(jq -r '.status // empty' "$T/pod.json" 2>/dev/null)" = TERMINATED ]; then
    GONE=1
    say "  pod self-deleted after Azure exfil"
    break
  fi
  sleep 15
done
exit 0
