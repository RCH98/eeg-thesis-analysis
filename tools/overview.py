"""Combine the per-participant summaries (outputs/summary_<ID>.json) into one overview table.

Usage:  python3 tools/overview.py            (searches every notebook folder of the project)
Writes: overview_participants.csv in the project folder and prints a compact table.
"""
from pathlib import Path
import json

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
ROI_ELECTRODES = {"Frontal": ["F3", "F4"], "Parietal": ["P3", "P4", "P7", "P8"], "Occipital": ["O1", "O2"]}

rows = []
for f in sorted(PROJECT.glob("*/outputs/summary_*.json")):
    s = json.loads(f.read_text())
    usable = s["usable_electrodes"]          # criteria applied in the notebook: 60 s of clean baseline, 10% of the process
    main = s["trend_rho"]["main cleaning"]
    rows.append({
        "participant": "P" + s["participant"][:2],
        "folder": s["participant"],
        "sd_card": s["sd_card_data"],
        "rec_min": s["recording_min"],
        "baseline_s": s["baseline_s"],
        "baseline_still": s["baseline_still"],
        "gap_min": s["gap_before_process_min"],
        "process_min": s["process_min"],
        "n_assemblies": s["n_assemblies"],
        "assembly_median_s": s["assembly_median_s"],
        "marker_problems": s["marker_problems"],
        "tags_within_5s": s["tags_within_5s"],
        "lost_packets": s["lost_packets"],
        "blink_pct": s["blink_process_pct"],
        "unavailable_electrodes": ", ".join(c for m in ROI_ELECTRODES.values() for c in m if c not in usable) or "-",
        **{f"{roi}_usable": sum(c in usable for c in members) for roi, members in ROI_ELECTRODES.items()},
        "posterior_beta_pct": s["posterior_beta_change_pct"],
        "posterior_beta_pct_strict_muscle": s["posterior_beta_change_pct_strict_muscle"],
        "duration_rho": s["duration_rho"],
        "rho_frontal_theta": main.get("Frontal theta"),
        "rho_parietal_alpha": main.get("Parietal alpha"),
        "rho_occipital_alpha": main.get("Occipital alpha"),
        "rho_theta_alpha": main.get("Theta/alpha ratio"),
        "rho_engagement": main.get("Engagement index"),
        "rho_fatigue": main.get("Fatigue index"),
    })

table = pd.DataFrame(rows).set_index("participant")
table.to_csv(PROJECT / "overview_participants.csv")
pd.set_option("display.width", 250, "display.max_columns", 40)
print(table.to_string())
print(f"\n{len(table)} participants -> {PROJECT / 'overview_participants.csv'}")
