#!/bin/bash
# boot_patchbay.sh: tri-mode on-pod boot, Qwen/Qwen3-14B Patchbay pilot runner,
# and autonomous Azure Blob exfiltration script for patchbay.
#
# ISOLATION & SAFETY:
#   - Isolated pod paths: /run/pb and /var/log/pb.
#   - HF_HOME is forced to /models/hf_cache (120 GB container disk, NEVER /workspace/hf_cache).
#   - Pod name pb-<stamp>-<rand> + PB_LIFETIME_S env var is guarded 24/7 by dedicated
#     patchbay-reaper.timer on vm-afriat-control.
#   - Self-deletes via RunPod API when PB_LIFETIME_S expires or /run/pb/delete_now appears.
#
# Modes:
#   1. Default (pod PID 1 entrypoint):
#        Starts hard-lifetime watchdog (with emergency partial Azure exfil), installs/starts
#        locked-down sshd (single pinned ed25519 key), verifies PyTorch/CUDA/Transformers,
#        prefetches & verifies ONLY Qwen/Qwen3-14B (pinned SHA from config/pins.json) into
#        /models/hf_cache, writes /var/log/pb/weights_manifest.json, prints WEIGHTS_OK +
#        DISK: + PILOT_READY_FOR_SSH, then waits.
#   2. `--run-exfil <cmd...>` (invoked over SSH via setsid -f):
#        Immediately detaches stdio (`exec </dev/null >/dev/null 2>&1`), seeds live_tail.log
#        with boot DISK:/WEIGHTS_OK lines, runs a ~60s background checkpoint sync loop
#        uploading any new/updated pilot*.json, summary.json, live_tail.log, and status.json
#        to Azure Blob patchbay/runs/pilot01_<stamp>/, then writes final manifest.json +
#        results.tgz (SHA-256 in status.json) + var_log_pb.tgz and triggers self-deletion.
#   3. `--pilot-suite` (run inside `--run-exfil` from /workspace):
#        Verifies staged 30-axis consolidated emotional atlas under assets/emotion_bank/,
#        then executes scripts/run_patchbay_pilot.py for Qwen/Qwen3-14B.

set +x +v +a
set -uo pipefail
export LC_ALL=C

# ============================================================================
# Shared Azure Blob PUT helper (used by --run-exfil and --pilot-suite)
# ============================================================================
pb_az_put_file() {
  local local_path="$1" remote_name="$2" ctype="${3:-application/octet-stream}" log_file="${4:-/var/log/pb/exfil.log}" try code
  [ -f "$local_path" ] || return 1
  [ -n "${EXFIL_CONTAINER_URL:-}" ] && [ -n "${EXFIL_SAS:-}" ] && [ -n "${EXFIL_PREFIX:-}" ] || return 1
  for try in 1 2 3 4; do
    code="$(
      printf 'url = "%s/%s/%s?%s"\n' "$EXFIL_CONTAINER_URL" "$EXFIL_PREFIX" "$remote_name" "$EXFIL_SAS" |
        curl -q -sS --proto '=https' --tlsv1.2 --connect-timeout 15 --max-time 300 \
          -o /dev/null -w '%{http_code}' -X PUT \
          -H "x-ms-blob-type: BlockBlob" \
          -H "Content-Type: $ctype" \
          --data-binary @"$local_path" \
          --config - 2>/dev/null
    )" || true
    case "$code" in
      200|201) return 0 ;;
      *)
        printf '[pb-exfil] %s PUT %s try=%s HTTP=%s\n' "$(date -u +%H:%M:%SZ)" "$remote_name" "$try" "${code:-000}" >> "$log_file" 2>/dev/null || true
        sleep $((try * 3))
        ;;
    esac
  done
  return 1
}

pb_sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1"
  else
    shasum -a 256 "$1"
  fi | cut -d' ' -f1
}

# ============================================================================
# Mode 3: Patchbay Pilot Runner (`--pilot-suite`)
# ============================================================================
if [ "${1:-}" = "--pilot-suite" ]; then
  shift
  EXFIL_ENV="/run/pb/exfil_env"
  LOGDIR="/var/log/pb"
  if [ -f "$EXFIL_ENV" ]; then
    # shellcheck disable=SC1090
    . "$EXFIL_ENV"
  fi

  OUT_DIR="${EXFIL_OUT_DIR:-/workspace/results}"
  PHASE="${PB_PHASE:-pilot01}"
  MODEL_ID="${PB_MODEL:-Qwen/Qwen3-14B}"
  PILOT0_JSON="${PB_PILOT0_JSON:-}"
  if [ -z "$PILOT0_JSON" ] && [ -f "/workspace/assets/pilot0_calibration.json" ]; then
    PILOT0_JSON="assets/pilot0_calibration.json"
  fi
  if [ "$PHASE" = "pilot4" ] || [ "$PHASE" = "pilot5a" ]; then
    MAX_NEW_TOKENS="${PB_MAX_NEW_TOKENS:-256}"
  elif [ "$PHASE" = "pilot5b" ]; then
    MAX_NEW_TOKENS="${PB_MAX_NEW_TOKENS:-320}"
  elif [ "$PHASE" = "pilot1b" ] || [ "$PHASE" = "pilot2" ] || [ "$PHASE" = "pilot3" ] || [ -n "$PILOT0_JSON" ]; then
    MAX_NEW_TOKENS="${PB_MAX_NEW_TOKENS:-512}"
  else
    MAX_NEW_TOKENS="${PB_MAX_NEW_TOKENS:-1536}"
  fi
  ROSTER="${PB_ROSTER:-curated16}"
  MAX_BATCH_SIZE="${PB_MAX_BATCH_SIZE:-24}"
  SHARD_INDEX="${PB_SHARD_INDEX:-0}"
  NUM_SHARDS="${PB_NUM_SHARDS:-1}"
  CELL_CHUNK_SIZE="${PB_CELL_CHUNK_SIZE:-0}"
  RESUME_MATRIX_JSON="${PB_RESUME_MATRIX_JSON:-}"
  STAGE0_JSON="${PB_STAGE0_JSON:-}"
  N_PILOT0_GAMES="${PB_N_PILOT0_GAMES:-6}"
  N_OPENLOOP="${PB_N_OPENLOOP:-6}"
  N_PILOT1_GAMES="${PB_N_PILOT1_GAMES:-6}"
  N_SINGLE="${PB_N_SINGLE:-12}"
  N_CASCADE="${PB_N_CASCADE:-6}"
  N_TWOHOP="${PB_N_TWOHOP:-6}"
  N_STAGE_A="${PB_N_STAGE_A:-4}"
  N_STAGE_B="${PB_N_STAGE_B:-4}"
  TOP_K_PROMOTE="${PB_TOP_K_PROMOTE:-5}"
  DOSES="${PB_DOSES:-0.050,0.065}"
  SAVE_BANK_NPZ="${PB_SAVE_BANK_NPZ:-1}"
  AGENT_DIAL_ALPHA="${PB_AGENT_DIAL_ALPHA:-0.055}"
  DTYPE="${PB_DTYPE:-bfloat16}"
  SEED="${PB_SEED:-20261130}"

  ATLAS_JSONL="assets/emotion_bank/concepts_master_v1.jsonl"
  ATLAS_MANIFEST="assets/emotion_bank/MANIFEST.json"
  ATLAS_PRESETS="assets/emotion_bank/presets.json"

  export PYTHONUNBUFFERED=1
  export PYTHONPATH="/workspace/src${PYTHONPATH:+:$PYTHONPATH}"
  export HF_HOME="/models/hf_cache"
  export HF_HUB_DISABLE_TELEMETRY=1
  export HF_HUB_ENABLE_HF_TRANSFER=0

  mkdir -p "$OUT_DIR"
  cd /workspace || exit 2

  pb_log() {
    printf '[pb-pilot] %s %s\n' "$(date -u +%H:%M:%SZ)" "$*"
  }

  pb_log "DISK: $(df -h / "$HF_HOME" /workspace 2>/dev/null | awk 'NR>1 {printf "%s=%s/%s(avail:%s) ", $6, $3, $2, $4}' || true)"
  pb_log "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null | head -4 | tr '\n' ';' || echo unknown)"
  if [ -f "$LOGDIR/boot.log" ]; then
    grep -E 'WEIGHTS_OK|DOWNLOAD_ERR:' "$LOGDIR/boot.log" 2>/dev/null | while IFS= read -r b_line; do
      pb_log "$b_line"
    done
  fi

  # Verify staged 30-axis consolidated emotional atlas and SHA-256 checksums before GPU work
  pb_log "Verifying staged 30-axis consolidated emotional atlas under /workspace/assets/emotion_bank/"
  python3 - "$ATLAS_JSONL" "$ATLAS_MANIFEST" "$ATLAS_PRESETS" <<'PY' || exit 3
import hashlib
import json
import sys
from pathlib import Path

jsonl_path = Path(sys.argv[1])
manifest_path = Path(sys.argv[2])
presets_path = Path(sys.argv[3])

for p in (jsonl_path, manifest_path, presets_path):
    if not p.is_file():
        raise SystemExit(f"missing staged atlas file: {p}")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
files_obj = manifest.get("files", {})
checked = 0
for fname, path_obj in (("concepts_master_v1.jsonl", jsonl_path), ("presets.json", presets_path)):
    exp = None
    if isinstance(files_obj, dict):
        if fname in files_obj:
            entry = files_obj[fname]
            exp = entry.get("sha256") if isinstance(entry, dict) else entry
        else:
            for k, entry in files_obj.items():
                if isinstance(entry, dict) and (
                    entry.get("filename") == fname
                    or entry.get("path") == fname
                    or k == fname.replace(".jsonl", "").replace(".json", "")
                ):
                    exp = entry.get("sha256")
                    break
    if exp:
        got = sha256_file(path_obj)
        if got != exp:
            raise SystemExit(f"{fname}: SHA-256 mismatch (expected {exp}, got {got})")
        checked += 1

if checked == 0:
    raise SystemExit("MANIFEST.json did not contain verifiable SHA-256 for concepts_master_v1.jsonl")

rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
axes = sorted({r["concept"] for r in rows})
assert len(axes) == 30, f"expected 30 axes, got {len(axes)}"
assert len(rows) >= 600, f"expected >= 600 pairs, got {len(rows)}"
presets = json.loads(presets_path.read_text(encoding="utf-8"))
print(
    f"[pb-pilot] ATLAS_OK axes={len(axes)} pairs={len(rows)} sha_checked={checked} presets={len(presets)}",
    flush=True,
)
PY

  if [ -n "$PILOT0_JSON" ]; then
    [ -f "$PILOT0_JSON" ] || { pb_log "ERROR: missing staged pilot0_calibration.json: $PILOT0_JSON"; exit 3; }
    got_p0_sha="$(pb_sha256_of "$PILOT0_JSON")"
    if [ -n "${PB_PILOT0_SHA256:-}" ] && [ "$got_p0_sha" != "$PB_PILOT0_SHA256" ]; then
      pb_log "ERROR: pilot0_calibration.json SHA-256 mismatch (expected $PB_PILOT0_SHA256, got $got_p0_sha)"
      exit 3
    fi
    pb_log "PILOT0_JSON_OK path=${PILOT0_JSON} sha256=${got_p0_sha:0:12}"
  fi

  if [ "$PHASE" = "pilot5a" ]; then
    PILOT_CMD=(
      python3 scripts/run_pilot5a_literary_deconfound.py
      --model "$MODEL_ID"
      --atlas-jsonl "$ATLAS_JSONL"
      --atlas-manifest "$ATLAS_MANIFEST"
      --literary-jsonl "config/literary_register_v1.jsonl"
      --literary-manifest "config/literary_register_manifest.json"
      --out-dir "$OUT_DIR"
      --n-games-per-cell "$N_STAGE_B"
      --max-batch-size "$MAX_BATCH_SIZE"
      --max-new-tokens "$MAX_NEW_TOKENS"
      --dtype "$DTYPE"
      --seed "$SEED"
    )
    pb_log "PILOT_START phase=pilot5a model=${MODEL_ID} n_games_per_cell=${N_STAGE_B} max_batch_size=${MAX_BATCH_SIZE} max_new_tokens=${MAX_NEW_TOKENS} dtype=${DTYPE} seed=${SEED} out_dir=${OUT_DIR}"
  elif [ "$PHASE" = "pilot5b" ]; then
    PILOT_CMD=(
      python3 scripts/run_pilot5b_clean_endogenous.py
      --model "$MODEL_ID"
      --atlas-jsonl "$ATLAS_JSONL"
      --atlas-manifest "$ATLAS_MANIFEST"
      --out-dir "$OUT_DIR"
      --n-games-per-arm "$N_STAGE_B"
      --max-batch-size "$MAX_BATCH_SIZE"
      --max-new-tokens "$MAX_NEW_TOKENS"
      --dtype "$DTYPE"
      --seed "$SEED"
    )
    pb_log "PILOT_START phase=pilot5b model=${MODEL_ID} n_games_per_arm=${N_STAGE_B} max_batch_size=${MAX_BATCH_SIZE} max_new_tokens=${MAX_NEW_TOKENS} dtype=${DTYPE} seed=${SEED} out_dir=${OUT_DIR}"
  elif [ "$PHASE" = "pilot4" ]; then
    PILOT_CMD=(
      python3 scripts/run_pilot4_alpha_beta_heatmap.py
      --model "$MODEL_ID"
      --atlas-jsonl "$ATLAS_JSONL"
      --atlas-manifest "$ATLAS_MANIFEST"
      --out-dir "$OUT_DIR"
      --roster "$ROSTER"
      --shard-index "$SHARD_INDEX"
      --num-shards "$NUM_SHARDS"
      --cell-chunk-size "$CELL_CHUNK_SIZE"
      --n-games-per-cell "$N_STAGE_B"
      --max-batch-size "$MAX_BATCH_SIZE"
      --max-new-tokens "$MAX_NEW_TOKENS"
      --dtype "$DTYPE"
      --seed "$SEED"
    )
    [ -n "$RESUME_MATRIX_JSON" ] && [ -f "$RESUME_MATRIX_JSON" ] && PILOT_CMD+=(--resume-matrix-json "$RESUME_MATRIX_JSON")
    [ -n "$STAGE0_JSON" ] && [ -f "$STAGE0_JSON" ] && PILOT_CMD+=(--stage0-json "$STAGE0_JSON")
    pb_log "PILOT_START phase=pilot4 model=${MODEL_ID} roster=${ROSTER} shard=${SHARD_INDEX}/${NUM_SHARDS} chunk=${CELL_CHUNK_SIZE} n_games_per_cell=${N_STAGE_B} max_batch_size=${MAX_BATCH_SIZE} max_new_tokens=${MAX_NEW_TOKENS} dtype=${DTYPE} seed=${SEED} out_dir=${OUT_DIR}"
  elif [ "$PHASE" = "pilot3" ]; then
    PILOT_CMD=(
      python3 scripts/run_pilot3_stakes_sham_kl.py
      --model "$MODEL_ID"
      --atlas-jsonl "$ATLAS_JSONL"
      --atlas-manifest "$ATLAS_MANIFEST"
      --out-dir "$OUT_DIR"
      --max-new-tokens "$MAX_NEW_TOKENS"
      --n-stage-a "$N_STAGE_A"
      --n-stage-b "$N_STAGE_B"
      --dtype "$DTYPE"
      --seed "$SEED"
    )
    pb_log "PILOT_START phase=pilot3 model=${MODEL_ID} max_new_tokens=${MAX_NEW_TOKENS} n_stage_a=${N_STAGE_A} n_stage_b=${N_STAGE_B} dtype=${DTYPE} seed=${SEED} out_dir=${OUT_DIR}"
  elif [ "$PHASE" = "pilot2" ]; then
    PILOT_CMD=(
      python3 scripts/run_pilot2_tasting_flight.py
      --model "$MODEL_ID"
      --atlas-jsonl "$ATLAS_JSONL"
      --atlas-manifest "$ATLAS_MANIFEST"
      --out-dir "$OUT_DIR"
      --max-new-tokens "$MAX_NEW_TOKENS"
      --n-stage-a "$N_STAGE_A"
      --n-stage-b "$N_STAGE_B"
      --top-k-promote "$TOP_K_PROMOTE"
      --agent-dial-alpha "$AGENT_DIAL_ALPHA"
      --doses "$DOSES"
      --dtype "$DTYPE"
      --seed "$SEED"
    )
    if [ "$SAVE_BANK_NPZ" = "1" ]; then
      PILOT_CMD+=(--save-bank-npz)
    else
      PILOT_CMD+=(--no-save-bank-npz)
    fi
    pb_log "PILOT_START phase=pilot2 model=${MODEL_ID} max_new_tokens=${MAX_NEW_TOKENS} n_stage_a=${N_STAGE_A} n_stage_b=${N_STAGE_B} top_k_promote=${TOP_K_PROMOTE} agent_dial_alpha=${AGENT_DIAL_ALPHA} doses=${DOSES} save_bank_npz=${SAVE_BANK_NPZ} dtype=${DTYPE} seed=${SEED} out_dir=${OUT_DIR}"
  elif [ "$PHASE" = "pilot1b" ]; then
    [ -n "$PILOT0_JSON" ] || { pb_log "ERROR: pilot1b requires staged pilot0_calibration.json"; exit 3; }
    PILOT_CMD=(
      python3 scripts/run_pilot1b_contagion.py
      --model "$MODEL_ID"
      --atlas-jsonl "$ATLAS_JSONL"
      --atlas-manifest "$ATLAS_MANIFEST"
      --pilot0-json "$PILOT0_JSON"
      --out-dir "$OUT_DIR"
      --max-new-tokens "$MAX_NEW_TOKENS"
      --n-single "$N_SINGLE"
      --n-cascade "$N_CASCADE"
      --n-twohop "$N_TWOHOP"
      --agent-dial-alpha "$AGENT_DIAL_ALPHA"
      --dtype "$DTYPE"
      --seed "$SEED"
    )
    pb_log "PILOT_START phase=pilot1b model=${MODEL_ID} max_new_tokens=${MAX_NEW_TOKENS} n_single=${N_SINGLE} n_cascade=${N_CASCADE} n_twohop=${N_TWOHOP} agent_dial_alpha=${AGENT_DIAL_ALPHA} dtype=${DTYPE} seed=${SEED} pilot0_json=${PILOT0_JSON} out_dir=${OUT_DIR}"
  else
    PILOT_CMD=(
      python3 scripts/run_patchbay_pilot.py
      --model "$MODEL_ID"
      --atlas-jsonl "$ATLAS_JSONL"
      --atlas-manifest "$ATLAS_MANIFEST"
      --out-dir "$OUT_DIR"
      --max-new-tokens "$MAX_NEW_TOKENS"
      --n-pilot0-games "$N_PILOT0_GAMES"
      --n-openloop "$N_OPENLOOP"
      --n-pilot1-games "$N_PILOT1_GAMES"
      --dtype "$DTYPE"
      --seed "$SEED"
    )
    if [ -n "$PILOT0_JSON" ]; then
      PILOT_CMD+=(--pilot0-json "$PILOT0_JSON")
    fi
    pb_log "PILOT_START phase=${PHASE} model=${MODEL_ID} max_new_tokens=${MAX_NEW_TOKENS} n_pilot0_games=${N_PILOT0_GAMES} n_openloop=${N_OPENLOOP} n_pilot1_games=${N_PILOT1_GAMES} dtype=${DTYPE} seed=${SEED} pilot0_json=${PILOT0_JSON:-none} out_dir=${OUT_DIR}"
  fi
  t0="$(date +%s)"

  "${PILOT_CMD[@]}"
  rc=$?

  t1="$(date +%s)"
  elapsed=$((t1 - t0))
  pb_log "PILOT_DONE rc=${rc} elapsed=${elapsed}s out_dir=${OUT_DIR}"
  exit "$rc"
fi

# ============================================================================
# Mode 2: Autonomous Azure Blob Exfiltration Runner (`--run-exfil <cmd...>`)
# ============================================================================
if [ "${1:-}" = "--run-exfil" ]; then
  shift
  exec </dev/null >/dev/null 2>&1
  EXFIL_ENV="/run/pb/exfil_env"
  LOGDIR="/var/log/pb"
  mkdir -p "$LOGDIR" /run/pb

  log_ex() { printf '[pb-exfil] %s %s\n' "$(date -u +%H:%M:%SZ)" "$*" >> "$LOGDIR/exfil.log"; }

  [ -f "$EXFIL_ENV" ] || { log_ex "ERROR: missing $EXFIL_ENV"; exit 2; }
  # shellcheck disable=SC1090
  . "$EXFIL_ENV"

  : "${EXFIL_CONTAINER_URL:?}"
  : "${EXFIL_SAS:?}"
  : "${EXFIL_PREFIX:?}"
  : "${EXFIL_OUT_DIR:?}"
  SYNC_INTERVAL_S="${PB_SYNC_INTERVAL_S:-60}"
  [[ "$SYNC_INTERVAL_S" =~ ^[0-9]+$ ]] && [ "$SYNC_INTERVAL_S" -ge 15 ] && [ "$SYNC_INTERVAL_S" -le 300 ] || SYNC_INTERVAL_S=60
  mkdir -p "$EXFIL_OUT_DIR"

  az_put_file() {
    pb_az_put_file "$1" "$2" "${3:-application/octet-stream}" "$LOGDIR/exfil.log"
  }

  write_status_json() {
    local state="$1" rc="$2" res_ok="$3" res_sha="$4" msg="$5" man_sha="${6:-}" tmp="/run/pb/status_payload.json"
    python3 - "$tmp" "$state" "$rc" "$res_ok" "$res_sha" "$msg" "$STARTED_UTC" "$EXFIL_PREFIX" "$man_sha" <<'PY'
import datetime, json, sys
out_p, state, rc, res_ok, res_sha, msg, started, prefix, man_sha = sys.argv[1:10]
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
payload = {
    "state": state,
    "project": "patchbay",
    "prefix": prefix,
    "started_utc": started,
    "updated_utc": now,
    "exit_code": int(rc),
    "results_uploaded": bool(int(res_ok)),
    "results_tgz_sha256": res_sha,
    "manifest_sha256": man_sha,
    "note": msg,
}
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
PY
    az_put_file "$tmp" "status.json" "application/json" || log_ex "WARN: failed to PUT status.json ($state)"
  }

  CKPT_STATE="/run/pb/ckpt_sha.txt"
  : > "$CKPT_STATE"

  sync_checkpoints_once() {
    local synced=0 cand rel remote_name ctype cur_sha prev_sha stage_tmp="/run/pb/ckpt_stage.tmp"
    while IFS= read -r -d '' cand; do
      [ -s "$cand" ] || continue
      rel="${cand#"$EXFIL_OUT_DIR"/}"
      [ "$rel" = "manifest.json" ] && continue
      remote_name="$(printf '%s' "$rel" | tr ' ' '_')"
      if ! cp "$cand" "$stage_tmp" 2>/dev/null; then
        continue
      fi
      cur_sha="$(pb_sha256_of "$stage_tmp")"
      prev_sha="$(awk -v k="$remote_name" '$1 == k {print $2}' "$CKPT_STATE" | tail -n 1)"
      if [ "$cur_sha" != "${prev_sha:-}" ]; then
        ctype="application/json"
        case "$cand" in *.jsonl) ctype="application/x-ndjson" ;; esac
        if az_put_file "$stage_tmp" "$remote_name" "$ctype"; then
          printf '%s %s\n' "$remote_name" "$cur_sha" >> "$CKPT_STATE"
          log_ex "Synced checkpoint $remote_name (sha256=${cur_sha:0:12})"
          synced=$((synced + 1))
        fi
      fi
      rm -f "$stage_tmp"
    done < <(
      find "$EXFIL_OUT_DIR" -maxdepth 3 -type f \
        \( -name 'pilot*.json' -o -name 'summary.json' -o -name '*.json' -o -name '*.jsonl' \) \
        -print0 2>/dev/null
    )
    return 0
  }

  write_final_manifest() {
    local job_rc="$1"
    python3 - "$EXFIL_OUT_DIR" "$job_rc" "$LOGDIR/weights_manifest.json" "${PB_MODEL:-Qwen/Qwen3-14B}" "$EXFIL_PREFIX" "${PB_PHASE:-pilot01}" <<'PY'
import datetime
import hashlib
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
job_rc = int(sys.argv[2])
weights_manifest_src = Path(sys.argv[3])
model_id = sys.argv[4]
exfil_prefix = sys.argv[5]
phase = sys.argv[6]

if weights_manifest_src.is_file():
    dst = out_dir / "weights_manifest.json"
    if not dst.exists():
        dst.write_text(weights_manifest_src.read_text(encoding="utf-8"), encoding="utf-8")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

files = {}
for p in sorted(out_dir.rglob("*")):
    if p.is_file():
        rel = p.relative_to(out_dir).as_posix()
        if rel == "manifest.json":
            continue
        files[rel] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

manifest = {
    "schema_version": 1,
    "project": "patchbay",
    "phase": phase,
    "model": model_id,
    "run_prefix": exfil_prefix,
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "exit_code": job_rc,
    "succeeded": job_rc == 0,
    "file_count": len(files),
    "files": files,
}
(out_dir / "manifest.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY
  }

  STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  log_ex "Autonomous Patchbay pilot exfil starting prefix=$EXFIL_PREFIX out_dir=$EXFIL_OUT_DIR sync_interval=${SYNC_INTERVAL_S}s"

  # Seed patchbay_pilot.log with boot GPU / DISK / WEIGHTS_OK telemetry so live_tail.log carries them immediately
  : > "$LOGDIR/patchbay_pilot.log"
  if [ -f "$LOGDIR/boot.log" ]; then
    grep -E 'GPU:|DISK:|PY_ENV|WEIGHTS_OK|DOWNLOAD_ERR:' "$LOGDIR/boot.log" >> "$LOGDIR/patchbay_pilot.log" 2>/dev/null || true
  fi
  if [ -s "$LOGDIR/patchbay_pilot.log" ]; then
    tail -c 65536 "$LOGDIR/patchbay_pilot.log" > /run/pb/live_tail.log 2>/dev/null &&
      az_put_file /run/pb/live_tail.log "live_tail.log" "text/plain; charset=utf-8" || true
  fi
  write_status_json "running" 0 0 "" "patchbay ${PB_PHASE:-pilot01} job started on pod"

  checkpoint_sync_loop() {
    local waited
    while :; do
      waited=0
      while [ "$waited" -lt "$SYNC_INTERVAL_S" ]; do
        [ -f "/run/pb/job_done_flag" ] && return 0
        sleep 5
        waited=$((waited + 5))
      done
      [ -f "/run/pb/job_done_flag" ] && return 0
      if [ -s "$LOGDIR/patchbay_pilot.log" ]; then
        tail -c 65536 "$LOGDIR/patchbay_pilot.log" > /run/pb/live_tail.log 2>/dev/null &&
          az_put_file /run/pb/live_tail.log "live_tail.log" "text/plain; charset=utf-8" || true
      fi
      sync_checkpoints_once
      write_status_json "running" 0 0 "" "heartbeat"
    done
  }

  rm -f /run/pb/job_done_flag
  checkpoint_sync_loop &
  HB_PID=$!

  ( cd /workspace && "$@" ) >> "$LOGDIR/patchbay_pilot.log" 2>&1
  JOB_RC=$?

  touch /run/pb/job_done_flag
  for _ in 1 2 3 4 5 6; do
    kill -0 "$HB_PID" 2>/dev/null || break
    sleep 2
  done
  kill "$HB_PID" 2>/dev/null || true
  wait "$HB_PID" 2>/dev/null || true

  if [ -s "$LOGDIR/patchbay_pilot.log" ]; then
    tail -c 65536 "$LOGDIR/patchbay_pilot.log" > /run/pb/live_tail.log 2>/dev/null &&
      az_put_file /run/pb/live_tail.log "live_tail.log" "text/plain; charset=utf-8" || true
  fi

  # Final direct sync of any remaining pilot*.json / summary.json outputs
  sync_checkpoints_once

  # Write and upload final manifest.json
  write_final_manifest "$JOB_RC" || log_ex "WARN: failed to generate manifest.json"
  MAN_SHA=""
  if [ -f "$EXFIL_OUT_DIR/manifest.json" ]; then
    MAN_SHA="$(pb_sha256_of "$EXFIL_OUT_DIR/manifest.json")"
    az_put_file "$EXFIL_OUT_DIR/manifest.json" "manifest.json" "application/json" || true
  fi

  # Pack and upload final results.tgz with SHA-256 verification metadata
  RES_UPLOADED=0
  RES_SHA=""
  if [ -d "$EXFIL_OUT_DIR" ] && [ "$(ls -A "$EXFIL_OUT_DIR" 2>/dev/null | wc -l)" -gt 0 ]; then
    if tar -C "$EXFIL_OUT_DIR" -czf /tmp/pb_results.tgz . 2>>"$LOGDIR/exfil.log"; then
      RES_SHA="$(pb_sha256_of /tmp/pb_results.tgz)"
      if az_put_file /tmp/pb_results.tgz "results.tgz" "application/gzip"; then
        RES_UPLOADED=1
        log_ex "Uploaded results.tgz (sha256=$RES_SHA)"
      fi
      rm -f /tmp/pb_results.tgz
    fi
  fi

  if tar -C "$LOGDIR" -czf /tmp/pb_var_log.tgz . 2>/dev/null; then
    az_put_file /tmp/pb_var_log.tgz "var_log_pb.tgz" "application/gzip" || true
    rm -f /tmp/pb_var_log.tgz
  fi

  if [ "$JOB_RC" = 0 ] && [ "$RES_UPLOADED" = 1 ]; then
    write_status_json "succeeded" 0 1 "$RES_SHA" "patchbay ${PB_PHASE:-pilot01} completed and exfiltrated cleanly" "$MAN_SHA"
  else
    write_status_json "failed" "$JOB_RC" "$RES_UPLOADED" "$RES_SHA" "patchbay ${PB_PHASE:-pilot01} exited rc=$JOB_RC res_uploaded=$RES_UPLOADED" "$MAN_SHA"
  fi

  rm -f "$EXFIL_ENV" /run/pb/live_tail.log /run/pb/status_payload.json /run/pb/ckpt_sha.txt /run/pb/ckpt_stage.tmp
  log_ex "Triggering immediate pod self-delete (rc=$JOB_RC)"
  printf 'autonomous-exfil-done rc=%s\n' "$JOB_RC" > /run/pb/delete_now
  exit "$JOB_RC"
fi

# ============================================================================
# Mode 1: Pod PID 1 Entrypoint Boot + Hard Watchdog + SSH + Weight Prefetch
# ============================================================================
umask 022
PATH="$PATH:/usr/sbin:/sbin"

R="${PB_ROOT:-}"
RUN="$R/run/pb"
LOGDIR="$R/var/log/pb"
SSHDIR="$R/etc/ssh"
CODE="$R/workspace"
HF_CACHE="${PB_HF_HOME:-$R/models/hf_cache}"
TICK="${PB_TICK_S:-5}"
RETRY="${PB_RETRY_S:-60}"
re_secs='^[0-9]{1,4}(\.[0-9]{1,3})?$'
[[ "$TICK" =~ $re_secs ]] || TICK=5
[[ "$RETRY" =~ $re_secs ]] || RETRY=60
readonly API="https://api.runpod.io/v2"

log() {
  printf '[pb-boot] %s\n' "$*"
  [ -d "$LOGDIR" ] && printf '[pb-boot] %s\n' "$*" >> "$LOGDIR/boot.log"
  return 0
}

POD_KEY="${RUNPOD_API_KEY:-}"
unset RUNPOD_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN

die_early() { log "BOOT_FAILED $*"; log "cannot self-delete; launcher/reaper will delete this pod"; exit 1; }

MODE="${PB_MODE:-pilot01}"
case "$MODE" in pilot01|pilot0|pilot1|pilot1b|pilot2|pilot3|pilot4|pilot5a|pilot5b|both|pilot|probe) ;; *) die_early "PB_MODE must be pilot01, pilot0, pilot1, pilot1b, pilot2, pilot3, pilot4, pilot5a, pilot5b, both, pilot, or probe" ;; esac
LIFETIME="${PB_LIFETIME_S:-${CH_LIFETIME_S:-}}"
re_int='^[0-9]+$'
if ! [[ "$LIFETIME" =~ $re_int ]] || [ "$LIFETIME" -lt 1 ] || [ "$LIFETIME" -gt 21600 ]; then
  die_early "PB_LIFETIME_S must be 1..21600"
fi
POD_ID="${RUNPOD_POD_ID:-}"
re_id='^[A-Za-z0-9]{1,64}$'
[[ "$POD_ID" =~ $re_id ]] || die_early "RUNPOD_POD_ID missing or malformed"
[ -n "$POD_KEY" ] || die_early "RUNPOD_API_KEY (pod-scoped) missing"

mkdir -p "$RUN" "$LOGDIR" || die_early "cannot create $RUN"
rm -f "$RUN/delete_now"

self_delete() {
  printf 'Authorization: Bearer %s\n' "$POD_KEY" |
    curl -q -sS --proto '=https' --tlsv1.2 --connect-timeout 10 --max-time 30 \
      -o /dev/null -w '%{http_code}' -X DELETE -H @- "$API/pods/$POD_ID" 2>/dev/null
}

watchdog() {
  local end reason code now
  log "watchdog started: lifetime $LIFETIME s"
  end=$(( $(date +%s) + LIFETIME ))
  while :; do
    now="$(date +%s)"
    if [ "$now" -ge "$end" ]; then reason="lifetime of $LIFETIME s reached"; break; fi
    if [ -e "$RUN/delete_now" ]; then reason="delete requested"; break; fi
    sleep "$TICK"
  done
  log "WATCHDOG $reason; deleting this pod"
  if [ -f "$RUN/exfil_env" ]; then
    (
      # Best-effort emergency partial exfil if lifetime expires before --run-exfil finishes
      # shellcheck disable=SC1090
      . "$RUN/exfil_env"
      if [ -n "${EXFIL_CONTAINER_URL:-}" ] && [ -n "${EXFIL_SAS:-}" ] && [ -n "${EXFIL_PREFIX:-}" ]; then
        if [ -s "$LOGDIR/patchbay_pilot.log" ]; then
          tail -c 65536 "$LOGDIR/patchbay_pilot.log" > /tmp/pb_wd_tail.log 2>/dev/null &&
            printf 'url = "%s/%s/live_tail.log?%s"\n' "$EXFIL_CONTAINER_URL" "$EXFIL_PREFIX" "$EXFIL_SAS" |
              curl -q -sS --proto '=https' --tlsv1.2 --max-time 30 -o /dev/null -X PUT \
                -H 'x-ms-blob-type: BlockBlob' -H 'Content-Type: text/plain; charset=utf-8' \
                --data-binary @/tmp/pb_wd_tail.log --config - 2>/dev/null || true
          rm -f /tmp/pb_wd_tail.log
        fi
        if [ -n "${EXFIL_OUT_DIR:-}" ] && [ -d "$EXFIL_OUT_DIR" ] && [ "$(ls -A "$EXFIL_OUT_DIR" 2>/dev/null | wc -l)" -gt 0 ]; then
          while IFS= read -r -d '' cand; do
            [ -s "$cand" ] || continue
            rel="${cand#"$EXFIL_OUT_DIR"/}"
            remote_name="$(printf '%s' "$rel" | tr ' ' '_')"
            printf 'url = "%s/%s/%s?%s"\n' "$EXFIL_CONTAINER_URL" "$EXFIL_PREFIX" "$remote_name" "$EXFIL_SAS" |
              curl -q -sS --proto '=https' --tlsv1.2 --max-time 30 -o /dev/null -X PUT \
                -H 'x-ms-blob-type: BlockBlob' -H 'Content-Type: application/json' \
                --data-binary @"$cand" --config - 2>/dev/null || true
          done < <(find "$EXFIL_OUT_DIR" -maxdepth 3 -type f \( -name 'pilot*.json' -o -name 'summary.json' \) -print0 2>/dev/null)
          tar -C "$EXFIL_OUT_DIR" -czf /tmp/pb_wd_res.tgz . 2>/dev/null &&
            printf 'url = "%s/%s/results_partial.tgz?%s"\n' "$EXFIL_CONTAINER_URL" "$EXFIL_PREFIX" "$EXFIL_SAS" |
              curl -q -sS --proto '=https' --tlsv1.2 --max-time 60 -o /dev/null -X PUT \
                -H 'x-ms-blob-type: BlockBlob' -H 'Content-Type: application/gzip' \
                --data-binary @/tmp/pb_wd_res.tgz --config - 2>/dev/null || true
          rm -f /tmp/pb_wd_res.tgz
        fi
        if [ -d "$LOGDIR" ]; then
          tar -C "$LOGDIR" -czf /tmp/pb_wd_log.tgz . 2>/dev/null &&
            printf 'url = "%s/%s/var_log_pb_partial.tgz?%s"\n' "$EXFIL_CONTAINER_URL" "$EXFIL_PREFIX" "$EXFIL_SAS" |
              curl -q -sS --proto '=https' --tlsv1.2 --max-time 30 -o /dev/null -X PUT \
                -H 'x-ms-blob-type: BlockBlob' -H 'Content-Type: application/gzip' \
                --data-binary @/tmp/pb_wd_log.tgz --config - 2>/dev/null || true
          rm -f /tmp/pb_wd_log.tgz
        fi
        python3 - "$EXFIL_PREFIX" "$reason" <<'PY' > /tmp/pb_wd_status.json 2>/dev/null || true
import datetime, json, sys
print(json.dumps({
    "state": "failed",
    "project": "patchbay",
    "prefix": sys.argv[1],
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "exit_code": 124,
    "results_uploaded": False,
    "results_tgz_sha256": "",
    "note": f"watchdog terminated pod: {sys.argv[2]}",
}, indent=2))
PY
        if [ -s /tmp/pb_wd_status.json ]; then
          printf 'url = "%s/%s/status.json?%s"\n' "$EXFIL_CONTAINER_URL" "$EXFIL_PREFIX" "$EXFIL_SAS" |
            curl -q -sS --proto '=https' --tlsv1.2 --max-time 20 -o /dev/null -X PUT \
              -H 'x-ms-blob-type: BlockBlob' -H 'Content-Type: application/json' \
              --data-binary @/tmp/pb_wd_status.json --config - 2>/dev/null || true
          rm -f /tmp/pb_wd_status.json
        fi
      fi
    ) || true
  fi
  while :; do
    code="$(self_delete)" || true
    case "$code" in
      200|204) log "SELF_DELETE ok (HTTP $code)"; exit 0 ;;
      *)       log "SELF_DELETE FAILED (HTTP ${code:-none}); retrying in $RETRY s" ;;
    esac
    sleep "$RETRY"
  done
}

watchdog &
WD_PID=$!
sleep 0.2

fail() {
  log "BOOT_FAILED $*"
  printf 'boot failed\n' > "$RUN/delete_now"
  wait "$WD_PID"
  exit 1
}

# --- 2. Locked-down SSH: one pinned ed25519 key, fresh host key -------------
FPR="${PB_SSH_KEY_FPR:-}"
KEY="${PUBLIC_KEY:-}"
re_key='^ssh-ed25519 [A-Za-z0-9+/]+={0,2}( [A-Za-z0-9._@-]{1,64})?$'
[ "$(printf '%s' "$KEY" | grep -c .)" = "1" ] || fail "PUBLIC_KEY must hold exactly one key"
[[ "$KEY" =~ $re_key ]] || fail "PUBLIC_KEY is not a single ssh-ed25519 key"
re_fpr='^SHA256:[A-Za-z0-9+/]{43}$'
[[ "$FPR" =~ $re_fpr ]] || fail "PB_SSH_KEY_FPR malformed"

mkdir -p "$SSHDIR" || fail "cannot create $SSHDIR"
if ! command -v sshd >/dev/null 2>&1; then
  log "installing openssh-server"
  DEBIAN_FRONTEND=noninteractive apt-get update -qq > "$LOGDIR/apt.log" 2>&1 &&
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends openssh-server \
      >> "$LOGDIR/apt.log" 2>&1 || fail "apt-get could not install openssh-server"
fi

AUTH="$SSHDIR/pb_authorized_keys"
printf '%s\n' "$KEY" > "$RUN/key.pub"
got="$(ssh-keygen -lf "$RUN/key.pub" 2>/dev/null | cut -d' ' -f2)"
[ "$got" = "$FPR" ] || fail "PUBLIC_KEY fingerprint does not match PB_SSH_KEY_FPR"
printf 'restrict,port-forwarding,permitopen="127.0.0.1:8000" %s\n' "$KEY" > "$AUTH" || fail "cannot write $AUTH"
chmod 644 "$AUTH"

HOSTKEY="$SSHDIR/pb_host_ed25519_key"
rm -f "$HOSTKEY" "$HOSTKEY.pub"
ssh-keygen -q -t ed25519 -N '' -C pb-pod-host -f "$HOSTKEY" >/dev/null 2>&1 || fail "cannot make host key"

CONF="$SSHDIR/pb_sshd_config"
cat > "$CONF" <<EOF || fail "cannot write $CONF"
Port 22
ListenAddress 0.0.0.0
HostKey $HOSTKEY
PidFile $RUN/sshd.pid
AuthorizedKeysFile $AUTH
AuthorizedKeysCommand none
AuthorizedPrincipalsFile none
PubkeyAuthentication yes
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitEmptyPasswords no
HostbasedAuthentication no
UsePAM no
PermitRootLogin prohibit-password
AllowUsers root
StrictModes yes
AllowAgentForwarding no
AllowTcpForwarding local
PermitOpen 127.0.0.1:8000
GatewayPorts no
X11Forwarding no
PermitTunnel no
PermitUserEnvironment no
MaxAuthTries 3
LoginGraceTime 20
ClientAliveInterval 30
ClientAliveCountMax 4
LogLevel VERBOSE
EOF
mkdir -p "$R/run/sshd"
SSHD_BIN="$(command -v sshd)"
"$SSHD_BIN" -t -f "$CONF" > "$LOGDIR/sshd_test.log" 2>&1 || fail "sshd rejected its config"
"$SSHD_BIN" -f "$CONF" -E "$LOGDIR/sshd.log" || fail "sshd did not start"
log "SSH_HOST_KEY $(cut -d' ' -f1,2 "$HOSTKEY.pub")"
log "SSH_READY (key $FPR only)"
log "GPU: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -4 | tr '\n' ';' || echo unknown)"

if [ "$MODE" = probe ]; then
  log "PROBE_READY"
  wait "$WD_PID"
  exit 0
fi

# --- 3. Python/CUDA check + Qwen/Qwen3-14B weight prefetch & verification ---
mkdir -p "$CODE" "$CODE/results" "$HF_CACHE" || fail "cannot create workspace directories"
log "DISK: $(df -h / "$HF_CACHE" "$CODE" 2>/dev/null | awk 'NR>1 {printf "%s=%s/%s(avail:%s) ", $6, $3, $2, $4}' || true)"

PY_INFO="$(python3 - <<'PY' 2>>"$LOGDIR/boot.log"
import torch, transformers, huggingface_hub, numpy
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
dev = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"torch={torch.__version__} transformers={transformers.__version__} hf_hub={huggingface_hub.__version__} gpu={dev} vram_gb={vram_gb:.1f}")
PY
)" || fail "Python/CUDA/Transformers runtime verification failed"
log "PY_ENV $PY_INFO"

MODELS_LIST="${PB_MODELS:-Qwen/Qwen3-14B}"
[ -n "$MODELS_LIST" ] || fail "PB_MODELS is empty"
[ "$MODELS_LIST" = "Qwen/Qwen3-14B" ] || fail "PB_MODELS must be Qwen/Qwen3-14B only (got: $MODELS_LIST)"

log "prefetching HuggingFace weights into $HF_CACHE: $MODELS_LIST"
export HF_HOME="$HF_CACHE"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_ENABLE_HF_TRANSFER=0

REVS_JSON="${PB_MODEL_REVS_JSON:-}"
[ -n "$REVS_JSON" ] || REVS_JSON="{}"

if ! WEIGHT_SUMMARY="$(python3 - "$LOGDIR/weights_manifest.json" "$MODELS_LIST" "$REVS_JSON" <<'PY' 2>>"$LOGDIR/download.log"
import json
import sys
import time
from pathlib import Path
from huggingface_hub import snapshot_download

manifest_out = Path(sys.argv[1])
models = [m.strip() for m in sys.argv[2].split() if m.strip()]
revs = json.loads(sys.argv[3]) if sys.argv[3].strip() else {}

if models != ["Qwen/Qwen3-14B"]:
    print(f"WEIGHTS_BAD unexpected model list: {models}", file=sys.stderr)
    sys.exit(1)

results = {}
total_files = 0
total_bytes = 0

for repo_id in models:
    pinned_rev = revs.get(repo_id) or None
    if not pinned_rev:
        print(f"WEIGHTS_BAD {repo_id}: missing pinned revision in PB_MODEL_REVS_JSON", file=sys.stderr)
        sys.exit(1)
    snap_dir = None
    last_err = None
    for attempt in range(1, 4):
        try:
            snap_dir = snapshot_download(
                repo_id=repo_id,
                revision=pinned_rev,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.onnx"],
            )
            break
        except Exception as exc:
            last_err = exc
            print(f"[pb-download] {repo_id} attempt={attempt} failed: {exc}", file=sys.stderr, flush=True)
            time.sleep(attempt * 5)
    if not snap_dir:
        print(f"WEIGHTS_BAD {repo_id}: {last_err}", file=sys.stderr)
        sys.exit(1)

    snap_path = Path(snap_dir)
    if not (snap_path / "config.json").is_file():
        print(f"WEIGHTS_BAD {repo_id}: missing config.json in {snap_path}", file=sys.stderr)
        sys.exit(1)
    st_files = list(snap_path.glob("*.safetensors"))
    if not st_files:
        print(f"WEIGHTS_BAD {repo_id}: no .safetensors files in {snap_path}", file=sys.stderr)
        sys.exit(1)

    m_files = 0
    m_bytes = 0
    for p in snap_path.rglob("*"):
        if p.is_file():
            m_files += 1
            m_bytes += p.stat().st_size
    total_files += m_files
    total_bytes += m_bytes
    results[repo_id] = {
        "revision": pinned_rev,
        "pinned_revision": pinned_rev,
        "resolved_snapshot": str(snap_path),
        "resolved_commit": snap_path.name,
        "files": m_files,
        "safetensors_shards": len(st_files),
        "bytes": m_bytes,
    }

manifest_out.write_text(
    json.dumps({"models": results, "total_files": total_files, "total_bytes": total_bytes}, indent=2) + "\n",
    encoding="utf-8",
)
print(f"models={len(results)} files={total_files} bytes={total_bytes}")
PY
)"; then
  if [ -s "$LOGDIR/download.log" ]; then
    while IFS= read -r err_line; do
      log "DOWNLOAD_ERR: $err_line"
    done < <(tail -n 20 "$LOGDIR/download.log")
  fi
  fail "WEIGHTS_BAD prefetch failed (see DOWNLOAD_ERR lines above)"
fi

log "WEIGHTS_OK $WEIGHT_SUMMARY"
log "DISK: $(df -h / "$HF_CACHE" "$CODE" 2>/dev/null | awk 'NR>1 {printf "%s=%s/%s(avail:%s) ", $6, $3, $2, $4}' || true)"
log "PILOT_READY_FOR_SSH"
wait "$WD_PID"
