import json
from pathlib import Path


def test_budget_and_slot_configured() -> None:
    root = Path(__file__).resolve().parents[1]
    budget = json.loads((root / "config" / "budget.json").read_text(encoding="utf-8"))
    slot = json.loads((root / "config" / "resource_slot.json").read_text(encoding="utf-8"))
    assert budget["total_usd"] == 25.0
    assert slot["slug"] == "patchbay"
    assert slot["pod_prefix"] == "pb-"
    assert slot["legacy_pod_prefixes"] == ["ch-pb-"]
    assert slot["env_prefix"] == "PB_"
    assert slot["port_base"] == 19100
    assert slot["blob_prefix"] == "patchbay"
    assert slot["reaper_timer"] == "patchbay-reaper.timer"
