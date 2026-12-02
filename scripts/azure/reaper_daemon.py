#!/usr/bin/env python3
"""patchbay-reaper: 24/7 Out-of-Band RunPod Backup Reaper & Azure Heartbeat Daemon.

Runs every 60s via systemd timer (`patchbay-reaper.timer`) on `vm-afriat-control`.
- Pure Python 3 stdlib (zero external dependencies).
- Reads RunPod API key from PB_RUNPOD_KEY_FILE (default: /etc/afriat/runpod.key, 0640), never in argv/env.
- Authenticates to Azure Blob Storage via VM System-Assigned Managed Identity (IMDS).
- Strictly isolated to `pb-*` pods only (never touches pods from sibling projects):
    1) Exceeds `PB_LIFETIME_S + GRACE_SECONDS` (default +240s after pod watchdog), OR
    2) Hangs in container pull / non-RUNNING state (`runtime == null`) for > PULL_HANG_SECONDS (720s).
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import re
import socket
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request

RUNPOD_API = "https://api.runpod.io/v2"
IMDS_TOKEN_URL = (
    "http://169.254.169.254/metadata/identity/oauth2/token"
    "?api-version=2018-02-01&resource=https%3A%2F%2Fstorage.azure.com%2F"
)

KEY_FILE = Path(os.environ.get("PB_RUNPOD_KEY_FILE", "/etc/afriat/runpod.key"))
STATE_DIR = Path(os.environ.get("PB_REAPER_STATE_DIR", "/var/lib/patchbay-reaper"))
AZ_ACCOUNT = os.environ.get("PB_AZURE_STORAGE_ACCOUNT", "stafriat5e1ae527")
AZ_CONTAINER = os.environ.get("PB_AZURE_CONTAINER", "afriat-runs")
AZ_PREFIX = os.environ.get("PB_AZURE_PREFIX", "patchbay")

DEFAULT_LIFETIME_S = int(os.environ.get("PB_REAPER_DEFAULT_MAX_S", "3600"))
GRACE_SECONDS = int(os.environ.get("PB_REAPER_GRACE_S", "240"))
PULL_HANG_SECONDS = int(os.environ.get("PB_REAPER_PULL_HANG_S", "720"))

RE_NAME_STAMP = re.compile(r"^pb-(?:[a-z0-9_-]+-)?(\d{8}T\d{6}Z)-[0-9a-f]{4,8}$")


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso_utc(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s: str | None) -> dt.datetime | None:
    if not s or not isinstance(s, str):
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%fZ", "%Y%m%dT%H%M%SZ"):
        try:
            return dt.datetime.strptime(s, fmt).replace(tzinfo=dt.timezone.utc)
        except ValueError:
            continue
    try:
        parsed = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return parsed.astimezone(dt.timezone.utc)
    except ValueError:
        return None


def get_imds_storage_token() -> str | None:
    req = urllib.request.Request(IMDS_TOKEN_URL, headers={"Metadata": "true"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            return payload.get("access_token")
    except Exception as exc:
        print(f"[pb-reaper] WARN: IMDS token fetch failed: {exc}", file=sys.stderr)
        return None


def put_azure_blob(blob_path: str, data: bytes, content_type: str = "application/json") -> bool:
    token = get_imds_storage_token()
    if not token:
        return False
    full_blob = f"{AZ_PREFIX.strip('/')}/{blob_path.lstrip('/')}"
    url = f"https://{AZ_ACCOUNT}.blob.core.windows.net/{AZ_CONTAINER}/{full_blob}"
    req = urllib.request.Request(
        url,
        data=data,
        method="PUT",
        headers={
            "Authorization": f"Bearer {token}",
            "x-ms-version": "2023-11-03",
            "x-ms-blob-type": "BlockBlob",
            "Content-Type": content_type,
        },
    )
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
            return resp.status in (200, 201)
    except Exception as exc:
        print(f"[pb-reaper] WARN: Azure Blob PUT failed ({full_blob}): {exc}", file=sys.stderr)
        return False


def rp_request(method: str, path: str, api_key: str) -> tuple[int, dict | list | None]:
    url = f"{RUNPOD_API}{path}"
    req = urllib.request.Request(
        url,
        method=method,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "patchbay-reaper/1.0",
        },
    )
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=20, context=ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else None)
    except urllib.error.HTTPError as he:
        raw = he.read().decode("utf-8", errors="replace") if he.fp else ""
        try:
            parsed = json.loads(raw) if raw.strip() else None
        except Exception:
            parsed = None
        return he.code, parsed
    except Exception as exc:
        print(f"[pb-reaper] ERROR: RunPod {method} {path} failed: {exc}", file=sys.stderr)
        return 0, None


def load_seen_state() -> dict[str, str]:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    p = STATE_DIR / "seen_pods.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_seen_state(seen: dict[str, str]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    p = STATE_DIR / "seen_pods.json"
    tmp = STATE_DIR / "seen_pods.json.tmp"
    tmp.write_text(json.dumps(seen, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(p)


def extract_pod_birth(pod: dict, seen: dict[str, str], now: dt.datetime) -> dt.datetime:
    pid = str(pod.get("id") or "")
    name = str(pod.get("name") or "")
    m = RE_NAME_STAMP.match(name)
    if m:
        parsed = parse_iso(m.group(1))
        if parsed is not None:
            return parsed
    for k in ("createdAt", "created_at", "lastStartedAt"):
        parsed = parse_iso(pod.get(k))
        if parsed is not None:
            return parsed
    if pid and pid in seen:
        parsed = parse_iso(seen[pid])
        if parsed is not None:
            return parsed
    return now


def extract_lifetime_s(pod: dict) -> int:
    env_obj = pod.get("env")
    if isinstance(env_obj, dict) and "PB_LIFETIME_S" in env_obj:
        try:
            val = int(env_obj["PB_LIFETIME_S"])
            if 60 <= val <= 86400:
                return val
        except (ValueError, TypeError):
            pass
    elif isinstance(env_obj, list):
        for item in env_obj:
            if isinstance(item, str) and item.startswith("PB_LIFETIME_S="):
                try:
                    val = int(item.split("=", 1)[1])
                    if 60 <= val <= 86400:
                        return val
                except (ValueError, TypeError):
                    pass
    return DEFAULT_LIFETIME_S


def should_reap_pod(
    pod: dict,
    seen: dict[str, str],
    now: dt.datetime,
    grace_seconds: int = GRACE_SECONDS,
    pull_hang_seconds: int = PULL_HANG_SECONDS,
) -> tuple[bool, str | None, dict]:
    """Pure decision helper for unit testing and live ticks. Strictly ignores non `pb-*` pods."""
    name = str(pod.get("name") or "")
    status = str(pod.get("status") or "")
    if not name.startswith("pb-") or status == "TERMINATED":
        return False, None, {}

    birth = extract_pod_birth(pod, seen, now)
    age_s = max(0, int((now - birth).total_seconds()))
    life_s = extract_lifetime_s(pod)
    hard_deadline_s = life_s + grace_seconds
    has_runtime = pod.get("runtime") is not None

    kill_reason = None
    if age_s >= hard_deadline_s:
        kill_reason = f"exceeded_hard_cap(age={age_s}s >= cap={hard_deadline_s}s)"
    elif status != "RUNNING" and not has_runtime and age_s >= pull_hang_seconds:
        kill_reason = f"pull_or_boot_hang(status={status}, age={age_s}s >= {pull_hang_seconds}s)"

    rec = {
        "name": name,
        "status": status,
        "age_s": age_s,
        "lifetime_s": life_s,
        "hard_deadline_s": hard_deadline_s,
        "data_center": (pod.get("machine") or {}).get("dataCenterId") or pod.get("dataCenterId"),
    }
    return kill_reason is not None, kill_reason, rec


def main() -> int:
    now = utc_now()
    host = socket.gethostname()

    if not KEY_FILE.exists() or KEY_FILE.stat().st_size == 0:
        hb = {
            "timestamp_utc": iso_utc(now),
            "host": host,
            "state": "awaiting_runpod_key",
            "key_file": str(KEY_FILE),
        }
        ok = put_azure_blob("_reaper/heartbeat.json", json.dumps(hb, indent=2).encode("utf-8"))
        print(f"[pb-reaper] awaiting_runpod_key (azure_heartbeat_ok={ok})")
        return 0

    api_key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not api_key:
        print("[pb-reaper] empty key file", file=sys.stderr)
        return 2

    code, data = rp_request("GET", "/pods", api_key)
    if code != 200 or data is None:
        hb = {"timestamp_utc": iso_utc(now), "host": host, "state": "runpod_api_error", "http_code": code}
        put_azure_blob("_reaper/heartbeat.json", json.dumps(hb, indent=2).encode("utf-8"))
        print(f"[pb-reaper] RunPod GET /pods returned HTTP {code}", file=sys.stderr)
        return 1

    raw_pods = data.get("pods", data) if isinstance(data, dict) else data
    if not isinstance(raw_pods, list):
        raw_pods = []

    seen = load_seen_state()
    active_ids: set[str] = set()
    inspected: list[dict] = []
    reaped: list[dict] = []
    other_active = 0

    for pod in raw_pods:
        if not isinstance(pod, dict):
            continue
        status = str(pod.get("status") or "")
        if status == "TERMINATED":
            continue
        pid = str(pod.get("id") or "")
        name = str(pod.get("name") or "")
        if not pid:
            continue
        active_ids.add(pid)
        if pid not in seen:
            seen[pid] = iso_utc(now)

        if not name.startswith("pb-"):
            other_active += 1
            continue

        detail_pod = pod
        if "env" not in pod:
            d_code, d_data = rp_request("GET", f"/pods/{urllib.parse.quote(pid)}", api_key)
            if d_code == 200 and isinstance(d_data, dict):
                detail_pod = d_data

        do_kill, kill_reason, rec = should_reap_pod(detail_pod, seen, now)
        inspected.append(rec)

        if do_kill and kill_reason:
            del_code, _ = rp_request("DELETE", f"/pods/{urllib.parse.quote(pid)}", api_key)
            event = {
                "timestamp_utc": iso_utc(now),
                "host": host,
                "action": "REAP_DELETE",
                "pod_name": name,
                "reason": kill_reason,
                "age_s": rec["age_s"],
                "delete_http_code": del_code,
            }
            reaped.append(event)
            stamp_slug = now.strftime("%Y%m%dT%H%M%SZ")
            put_azure_blob(f"_reaper/events/{stamp_slug}_{name}.json", json.dumps(event, indent=2).encode("utf-8"))
            print(f"[pb-reaper] REAPED {name}: {kill_reason} (HTTP {del_code})")

    seen = {k: v for k, v in seen.items() if k in active_ids}
    save_seen_state(seen)

    hb = {
        "timestamp_utc": iso_utc(now),
        "host": host,
        "state": "armed_ok",
        "active_pods": len(inspected),
        "active_pb_pods": len(inspected),
        "other_project_pods": other_active,
        "pods": inspected,
        "reaped_this_tick": reaped,
        "policy": {
            "grace_seconds_after_pod_watchdog": GRACE_SECONDS,
            "pull_hang_seconds": PULL_HANG_SECONDS,
            "default_lifetime_s": DEFAULT_LIFETIME_S,
        },
    }
    az_ok = put_azure_blob("_reaper/heartbeat.json", json.dumps(hb, indent=2).encode("utf-8"))
    print(f"[pb-reaper] tick ok: active_pb={len(inspected)} reaped={len(reaped)} azure_hb={az_ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
