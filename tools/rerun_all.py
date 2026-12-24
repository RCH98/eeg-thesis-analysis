"""Rebuild and execute the participant notebooks with the current build_notebook.py.

tools/participants.json lists, for every participant, the notebook, the EEG export, the corrected wristband tags and any
continuation export (paths relative to the shared data folder, whose location is read from data_root.txt or the
environment variable EEG_DATA_ROOT). Raw data are read in place and never modified.
Usage: python3 tools/rerun_all.py [participant ...]   (no arguments = all participants)
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("EEG_DATA_ROOT") or (ROOT / "data_root.txt").read_text(encoding="utf-8").strip())
WORKERS = 4


def make_local(folder):
    """OneDrive keeps files online-only; parallel downloads can be cancelled, so read missing files one at a time."""
    for f in sorted(p for p in Path(folder).glob("*") if p.is_file() and p.stat().st_blocks == 0 and p.stat().st_size):
        for _ in range(3):
            try:
                f.read_bytes()
                break
            except OSError:
                time.sleep(5)
        else:
            print("download failed:", f)


def run(item):
    pid, cfg = item
    nb = ROOT / cfg["notebook"]
    subprocess.run([sys.executable, str(ROOT / "tools" / "build_notebook.py"), str(nb), pid, cfg["eeg"], cfg["tags"], *cfg["continuation"]],
                   check=True, capture_output=True)
    with open(nb.with_name(f"run_{pid}.log"), "w") as fh:
        r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                            "--ExecutePreprocessor.timeout=900", str(nb)], stdout=fh, stderr=subprocess.STDOUT)
        fh.write(f"exit {r.returncode}\n")
    return pid, r.returncode


participants = json.loads((ROOT / "tools" / "participants.json").read_text())
chosen = {p: c for p, c in participants.items() if len(sys.argv) == 1 or any(a in p for a in sys.argv[1:])}
for c in chosen.values():
    for d in [c["eeg"], *c["continuation"]]:
        make_local(DATA_ROOT / d)
with ThreadPoolExecutor(WORKERS) as pool:
    results = list(pool.map(run, chosen.items()))
failed = [p for p, code in results if code]
print(f"{len(results) - len(failed)} of {len(results)} notebooks finished without errors", f"| failed: {failed}" if failed else "")
