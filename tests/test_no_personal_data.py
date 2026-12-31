"""Nothing in the repo may identify a participant.  Run: python -m pytest tests -q"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PERSONAL = {
    "participant or session id": rb"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    "recording file name": rb"_EPOCX_\d+_20\d\d",
    "exact session time": rb"\b17\d{8}\.\d",
}


def test_tracked_files_hold_no_personal_data():
    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    found = []
    for name in filter(None, files.stdout.decode().split("\0")):
        data = (ROOT / name).read_bytes()
        found += [f"{name}: {what}" for what, rx in PERSONAL.items() if re.search(rx, data)]
    assert not found, "Recode or untrack these:\n" + "\n".join(found)
