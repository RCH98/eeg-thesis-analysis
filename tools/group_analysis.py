"""Group tables and figures, built from the outputs of the participant notebooks.

Reads   */outputs/summary_<ID>.json, assemblies_<ID>.csv, markers_<ID>.csv and the secondary-task file of the shared folder
Writes  group_results/*.csv, group_results/plots/*.pdf (standardised plots, one page per measure),
        group_results/report_numbers.txt (every number quoted in the thesis), thesis/figures/group_*.pdf and
        thesis/tables/*.tex (the tables of the Results chapter and of the appendix)
Usage   python3 tools/group_analysis.py

Participants are labelled P01-P38 in everything that goes into the thesis. Group statistics are exploratory: one
coefficient per participant, summarised by sign counts, the median and a Wilcoxon signed-rank test against zero, without
correction for multiple comparisons.
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import kruskal, wilcoxon

PROJECT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT.parent / "thesis" / "figures"
TAB_DIR = PROJECT.parent / "thesis" / "tables"
OUT = PROJECT / "group_results"
TAB_DIR.mkdir(exist_ok=True)
(OUT / "plots").mkdir(parents=True, exist_ok=True)
DATA_ROOT = Path(os.environ.get("EEG_DATA_ROOT") or (PROJECT / "data_root.txt").read_text(encoding="utf-8").strip())

INDICATORS = ["Frontal theta", "Parietal alpha", "Occipital alpha", "Theta/alpha ratio", "Engagement index", "Fatigue index"]
ELECTRODES = ["F3", "F4", "P3", "P4", "P7", "P8", "O1", "O2"]
METHODS = {"main cleaning": "Baseline-normalised (main)", "log power": "Log power", "relative power": "Relative power"}
CHECKS = ["code 1 only", "stricter muscle limit", "blinks kept at F3/F4", "blinks excluded at all electrodes", "no cleaning"]
MODALITIES = ["NoSecondary", "Audio", "Move_A", "Move_B"]
BLUE, ORANGE, GREEN, GREY, INK, INK2 = "#257de0", "#f47230", "#2e9e6a", "#b8b8b8", "#191919", "#666666"
MOD_COLOR = dict(zip(MODALITIES, [INK2, BLUE, ORANGE, GREEN]))
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

S = {s["participant"]: s for s in (json.loads(p.read_text()) for p in PROJECT.glob("*/outputs/summary_*.json"))}
IDS = sorted(S)
LABEL = {p: f"P{p[:2]}" for p in IDS}
asm = pd.concat([pd.read_csv(p) for p in sorted(PROJECT.glob("*/outputs/assemblies_*.csv"))], ignore_index=True)
secondary = pd.read_excel(DATA_ROOT / "tipo secondary.xlsx")
by_number = {int(str(p).strip().lstrip("P")): m for p, m in zip(secondary.iloc[:, 0], secondary.iloc[:, 1])}
MOD = {p: by_number[int(p[:2])] for p in IDS}
report = []


def say(*text):
    line = " ".join(str(x) for x in text)
    print(line)
    report.append(line)


def num(v):
    return np.nan if v is None else float(v)


def rho(p, condition, indicator):
    return num(S[p]["trend_rho"][condition][indicator])


def stats(values):
    v = np.array([x for x in values if np.isfinite(x)])
    return {"n": len(v), "decrease": int((v < 0).sum()), "increase": int((v > 0).sum()),
            "median": round(float(np.median(v)), 2), "p": float(wilcoxon(v)[1])}


def show(st):
    return f"n {st['n']}, {st['decrease']} down / {st['increase']} up, median {st['median']:+.2f}, p {st['p']:.3g}"


def spread(values, digits=1):
    v = pd.Series([x for x in values if np.isfinite(x)])
    return f"median {v.median():.{digits}f}, IQR {v.quantile(.25):.{digits}f}-{v.quantile(.75):.{digits}f}, range {v.min():.{digits}f}-{v.max():.{digits}f}"


# 1. Recordings, markers -------------------------------------------------------------------------------------------
say(f"== Sessions ({len(IDS)} participants, {len(asm)} assemblies)")
for key, label in [("recording_min", "recording min"), ("baseline_s", "baseline s"), ("gap_before_process_min", "training interval min"),
                   ("process_min", "process min"), ("n_assemblies", "assemblies"), ("assembly_median_s", "assembly median s")]:
    say(f"{label}: {spread([S[p][key] for p in IDS])}")
pauses = asm.groupby("participant").apply(lambda g: (g["start_s"].shift(-1) - g["end_s"]).median())
say(f"pause between assemblies s (participant medians): {spread(pauses)}")
say("SD card:", sum(S[p]["sd_card_data"] for p in IDS), "| still baseline:", sum(S[p]["baseline_still"] for p in IDS),
    "| not still:", [LABEL[p] for p in IDS if not S[p]["baseline_still"]], "| lost packets:", {LABEL[p]: S[p]["lost_packets"] for p in IDS if S[p]["lost_packets"]})
say("tags within 5 s of an EEG marker %:", spread([100 * S[p]["tags_within_5s"] for p in IDS], 0),
    "| wristband minus headset clock s:", spread([S[p]["clock_difference_s"] for p in IDS]))
say("training interval below 5 min:", {LABEL[p]: S[p]["gap_before_process_min"] for p in IDS if S[p]["gap_before_process_min"] < 5})
markers = []
for f in sorted(PROJECT.glob("*/outputs/markers_*.csv")):
    t = pd.read_csv(f)
    t.insert(0, "participant", LABEL[f.stem.split("_")[-1]])
    t.insert(1, "folder", f.stem.split("_")[-1])
    markers.append(t)
markers = pd.concat([m for m in markers if len(m)], ignore_index=True)
markers.to_csv(OUT / "marker_report.csv", index=False)
say("marker problems:", len(markers), "in", markers["participant"].nunique(), "participants;", markers["problem"].str.replace(r"EEG marker [+-]\d+ s.*", "EEG marker >10 s from the tag", regex=True).value_counts().to_dict())
say("without any problem:", len(IDS) - markers["participant"].nunique())

# 2. Data quality ---------------------------------------------------------------------------------------------------
retained = pd.DataFrame({p: S[p]["retained_process_pct"] for p in IDS}).T[ELECTRODES]
usable = pd.DataFrame({p: {e: e in S[p]["usable_electrodes"] for e in ELECTRODES} for p in IDS}).T[ELECTRODES]
missing = {p: [n for n in INDICATORS if S[p]["trend_rho"]["main cleaning"][n] is None] for p in IDS}
pd.DataFrame([{"participant": LABEL[p], "folder": p, "secondary task": MOD[p],
               "unavailable electrodes": ", ".join(e for e in ELECTRODES if not usable.loc[p, e]) or "none",
               "missing indicators": ", ".join(missing[p]) or "none",
               **{f"valid assemblies: {n}": f"{S[p]['valid_assemblies'][n]}/{S[p]['n_assemblies']}" for n in INDICATORS}} for p in IDS]
             ).to_csv(OUT / "electrodes_and_missing_indicators.csv", index=False)
say("\n== Data quality")
say("retained % median per electrode:", retained.median().round(0).to_dict())
say("unavailable electrodes (participants):", (~usable).sum().to_dict(), "| no unavailable electrode:", int(usable.all(axis=1).sum()))
no_baseline = {p: [e for e in ELECTRODES if not usable.loc[p, e] and retained.loc[p, e] >= 10] for p in IDS}
say("unavailable electrodes in total:", int((~usable).sum().sum()), "| of these with enough data in the process but not enough clean baseline:",
    sum(map(len, no_baseline.values())), "in", sum(bool(v) for v in no_baseline.values()), "participants")
say("all usable: frontal", int(usable[["F3", "F4"]].all(axis=1).sum()), "parietal", int(usable[["P3", "P4", "P7", "P8"]].all(axis=1).sum()),
    "occipital", int(usable[["O1", "O2"]].all(axis=1).sum()), "| none usable: frontal", int((~usable[["F3", "F4"]]).all(axis=1).sum()),
    "parietal", int((~usable[["P3", "P4", "P7", "P8"]]).all(axis=1).sum()), "occipital", int((~usable[["O1", "O2"]]).all(axis=1).sum()))
say("missing indicators:", {n: [LABEL[p] for p in IDS if n in missing[p]] for n in INDICATORS})
say("median retained of the 8 electrodes, lowest:", {LABEL[p]: round(v) for p, v in retained.median(axis=1).sort_values().head(5).items()})
say("blink epochs % process:", spread([S[p]["blink_process_pct"] for p in IDS], 0), "| baseline:", spread([S[p]["blink_baseline_pct"] for p in IDS], 0),
    "| more in the process than at rest:", sum(S[p]["blink_process_pct"] > S[p]["blink_baseline_pct"] for p in IDS),
    "| highest:", {LABEL[p]: S[p]["blink_process_pct"] for p in sorted(IDS, key=lambda q: -S[q]["blink_process_pct"])[:3]})
for e in ["F3", "F4", "P3", "P4"]:
    v = np.array([num(S[p]["theta_blink_ratio"][e]) for p in IDS])
    v = v[np.isfinite(v)]
    say(f"theta with/without blink {e}: x{np.median(v):.1f} (IQR {np.quantile(v, .25):.1f}-{np.quantile(v, .75):.1f}), above 1 in {(v > 1).sum()} of {len(v)}")
for key, label in [("posterior_beta_change_pct", "posterior beta vs rest %"), ("posterior_beta_change_pct_strict_muscle", "same, stricter muscle limit")]:
    say(label + ":", spread([num(S[p][key]) for p in IDS], 0), "| highest:", {LABEL[p]: round(num(S[p][key])) for p in sorted(IDS, key=lambda q: -num(S[q][key]))[:5]})

say("parietal beta vs 30.5-45 Hz power across assemblies, rho:", spread([num(S[p]["beta_muscle_rho"]) for p in IDS], 2))

c2 = pd.DataFrame({p: S[p]["code2_pct"] for p in IDS}).T[ELECTRODES]
rows = []
for p in IDS:
    m, c = S[p]["trend_rho"]["main cleaning"], S[p]["trend_rho"]["code 1 only"]
    flips = [n for n in INDICATORS if None not in (m[n], c[n]) and np.sign(m[n]) != np.sign(c[n])]
    rows.append({"participant": LABEL[p], "folder": p, "code 2, % of time (median of 8 electrodes)": round(c2.loc[p].median(), 1),
                 "electrodes in code 2 for more than half of the session": ", ".join(e for e in ELECTRODES if c2.loc[p, e] > 50) or "none",
                 "retained %, main (median)": retained.loc[p].median(),
                 "retained %, code 1 only (median)": np.median([S[p]["retained_process_pct_code1_only"][e] for e in ELECTRODES]),
                 "trends that change direction": ", ".join(flips) or "none",
                 "indicators lost": ", ".join(n for n in INDICATORS if m[n] is not None and c[n] is None) or "none"})
code2 = pd.DataFrame(rows)
code2.to_csv(OUT / "code2_sensitivity.csv", index=False)
say("code 2: median over participants", code2.iloc[:, 2].median(), "% of time; highest", code2.iloc[:, 2].max(), "%;",
    "participants with an electrode > 50%:", int((code2.iloc[:, 3] != "none").sum()), "| direction changes in", int((code2["trends that change direction"] != "none").sum()),
    "participants | indicator lost in", int((code2["indicators lost"] != "none").sum()))

# 3. Trends: main result, checks, normalisations ---------------------------------------------------------------------
say("\n== Trends over the session (rho with assembly number)")
say("assembly duration:", show(stats([num(S[p]["duration_rho"]) for p in IDS])), "| IQR", np.quantile([S[p]["duration_rho"] for p in IDS], [.25, .75]).round(2),
    "| not decreasing:", [LABEL[p] for p in IDS if S[p]["duration_rho"] >= 0])
say("head rotation (95th percentile per assembly):", show(stats([num(S[p]["rotation_rho"]) for p in IDS])))
relative = asm["duration_s"] / asm.groupby("participant")["duration_s"].transform("median") * 100
by_number_of = relative.groupby(asm["assembly"])
say("duration, % of the participant's median, assemblies 1-6 and 12:", by_number_of.median().loc[[1, 2, 3, 4, 5, 6, 12]].round(0).to_dict())
rows = []
for n in INDICATORS:
    for cond in S[IDS[0]]["trend_rho"]:
        r, m = np.array([rho(p, cond, n) for p in IDS]), np.array([rho(p, "main cleaning", n) for p in IDS])
        ok = np.isfinite(r) & np.isfinite(m)
        rows.append({"indicator": n, "condition": cond, **stats(r), "compared with main": int(ok.sum()),
                     "direction changes": int((np.sign(r[ok]) != np.sign(m[ok])).sum()), "lost": int((np.isfinite(m) & ~np.isfinite(r)).sum()),
                     "same direction %": round(100 * float((np.sign(r[ok]) == np.sign(m[ok])).mean())),
                     "rank correlation with main": round(float(pd.Series(r[ok]).corr(pd.Series(m[ok]), method="spearman")), 2),
                     "median |difference in rho|": round(float(np.median(np.abs(r[ok] - m[ok]))), 2), "median |rho|": round(float(np.nanmedian(np.abs(r))), 2)})
trends = pd.DataFrame(rows)
trends.to_csv(OUT / "trends_all_conditions.csv", index=False)
for cond in S[IDS[0]]["trend_rho"]:
    say(f"[{cond}]")
    for r in trends[trends["condition"] == cond].to_dict("records"):
        say(f"   {r['indicator']}: {show(r)}" + ("" if cond == "main cleaning" else
            f" | direction changes {r['direction changes']} of {r['compared with main']}, lost {r['lost']}, same {r['same direction %']}%, rank corr {r['rank correlation with main']}, |d rho| {r['median |difference in rho|']}"))
for cond in CHECKS:
    changed = [p for p in IDS if any(np.isfinite([rho(p, cond, n), rho(p, "main cleaning", n)]).all() and np.sign(rho(p, cond, n)) != np.sign(rho(p, "main cleaning", n)) for n in INDICATORS)]
    say(f"participants with at least one direction change, {cond}: {len(changed)}")
poor = [p for p in IDS if p[:2] in ("27", "28")]
say("fatigue index without P27 and P28:", show(stats([rho(p, "main cleaning", "Fatigue index") for p in IDS if p not in poor])))
for roi in ["Frontal", "Parietal", "Occipital"]:
    say(f"fatigue index, {roi.lower()} region:", show(stats([num(S[p]["fatigue_rho_by_region"][roi]) for p in IDS])))
pair = [(rho(p, "main cleaning", "Frontal theta"), rho(p, "main cleaning", "Parietal alpha")) for p in IDS]
pair = [x for x in pair if np.isfinite(x).all()]
joint = {"theta up, alpha down": sum(a > 0 > b for a, b in pair), "theta up, alpha up": sum(a > 0 and b > 0 for a, b in pair),
         "theta down, alpha up": sum(a < 0 < b for a, b in pair), "theta down, alpha down": sum(a < 0 and b < 0 for a, b in pair)}
say(f"joint direction of frontal theta and parietal alpha ({len(pair)} participants):", joint)
fat = {p: rho(p, "main cleaning", "Fatigue index") for p in IDS}
say("all three signs of fatigue (theta up, alpha up, fatigue index up):", sum(rho(p, "main cleaning", "Frontal theta") > 0 and rho(p, "main cleaning", "Parietal alpha") > 0 and fat[p] > 0 for p in IDS))

say("\n== Level during the process relative to rest")
rows = []
for n in INDICATORS:
    for m in S[IDS[0]]["process_level"]:
        v = np.array([num(S[p]["process_level"][m][n]) for p in IDS])
        v = v[np.isfinite(v)]
        rows.append({"indicator": n, "method": m, "median": round(float(np.median(v)), 1), "above rest": int((v > 0).sum()), "below rest": int((v < 0).sum()), "p": float(wilcoxon(v)[1])})
level = pd.DataFrame(rows)
level.to_csv(OUT / "level_relative_to_rest.csv", index=False)
for r in level.to_dict("records"):
    say(f"   {r['indicator']} [{r['method']}]: median {r['median']:+.1f}, above {r['above rest']}, below {r['below rest']}, p {r['p']:.2g}")

# 4. Assembly completion time -----------------------------------------------------------------------------------------
say("\n== Assembly duration vs indicators")
rows = []
for n in INDICATORS:
    for key, label in [("duration_indicator_rho", "raw"), ("duration_indicator_partial_rho", "assembly number removed"),
                       ("duration_indicator_partial_rho_blinks_kept", "assembly number removed, blinks kept at F3/F4"),
                       ("duration_indicator_rho_strict_muscle", "raw, stricter muscle limit"),
                       ("duration_indicator_partial_rho_strict_muscle", "assembly number removed, stricter muscle limit")]:
        st = stats([num(S[p][key][n]) for p in IDS])
        rows.append({"indicator": n, "coefficient": label, **st})
        say(f"   {n} [{label}]: {show(st)}")
pd.DataFrame(rows).to_csv(OUT / "duration_vs_indicators.csv", index=False)
say("\n== What drives the beta-based indices: parietal power relative to rest")
for part in S[IDS[0]]["parietal_components"]:
    for what in ["trend", "duration", "duration, partial"]:
        say(f"   {part} [{what}]: {show(stats([num(S[p]['parietal_components'][part][what]) for p in IDS]))}")
up = [p for p in IDS if rho(p, "main cleaning", "Fatigue index") > 0]
say(f"of the {len(up)} participants whose fatigue index rises: beta falls in", sum(num(S[p]["parietal_components"]["beta, main cleaning"]["trend"]) < 0 for p in up),
    "and theta + alpha rises in", sum(num(S[p]["parietal_components"]["theta + alpha, main cleaning"]["trend"]) > 0 for p in up))

# 5. Secondary task ----------------------------------------------------------------------------------------------------
say("\n== Secondary task")
rows = []
for n in ["Assembly duration"] + INDICATORS:
    get = (lambda p: num(S[p]["duration_rho"])) if n == "Assembly duration" else (lambda p, n=n: rho(p, "main cleaning", n))
    groups = {m: [get(p) for p in IDS if MOD[p] == m and np.isfinite(get(p))] for m in MODALITIES}
    rows.append({"measure": n, **{m: f"{np.median(v) if abs(np.median(v)) >= 0.005 else 0:+.2f} ({len(v)})".replace("+0.00", "0.00") for m, v in groups.items()}, "Kruskal-Wallis p": round(float(kruskal(*groups.values())[1]), 3)})
modality = pd.DataFrame(rows)
modality.to_csv(OUT / "modality_trends.csv", index=False)
say(modality.to_string(index=False))
quality = pd.DataFrame([{"secondary task": m, "participants": " ".join(LABEL[p] for p in ps), "n": len(ps),
                         "retained % (median of participants)": round(float(np.median([retained.loc[p].median() for p in ps]))),
                         "retained %, parietal": round(float(np.median([retained.loc[p, ["P3", "P4", "P7", "P8"]].median() for p in ps]))),
                         "with an unavailable electrode": int(sum(not usable.loc[p].all() for p in ps)),
                         "head rotation (deg/s)": round(float(np.median([S[p]["assembly_rotation_median"] for p in ps])), 2),
                         "assembly duration (s)": round(float(np.median([S[p]["assembly_median_s"] for p in ps])))}
                        for m in MODALITIES for ps in [[p for p in IDS if MOD[p] == m]]])
quality.to_csv(OUT / "modality_data_quality.csv", index=False)
say(quality.to_string(index=False))
# LaTeX tables ----------------------------------------------------------------------------------------------------------
def tex(v, digits=2):
    return f"${v:+.{digits}f}$"


def tex_p(p):
    return "$<0.001$" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")


def esc(text):
    return str(text).replace("_", r"\_").replace("%", r"\%")


def write_table(name, columns, header, body):
    lines = [r"% Generated by eeg-thesis-analysis/tools/group_analysis.py: do not edit by hand", rf"\begin{{tabular}}{{{columns}}}",
             r"    \toprule", *["    " + h for h in header], r"    \midrule", *["    " + b + r" \\" for b in body], r"    \bottomrule", r"\end{tabular}"]
    (TAB_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def quartiles(values, d):
    v = pd.Series([x for x in values if np.isfinite(x)])
    f = lambda x: f"{x:.{d}f}"  # noqa: E731
    return f"{f(v.median())} & {f(v.quantile(.25))}--{f(v.quantile(.75))} & {f(v.min())}--{f(v.max())}"


write_table("session_structure", "lrrr", [r"Quantity & Median & IQR & Range \\"], [f"{label} & {quartiles([S[p][k] for p in IDS], d)}" for k, label, d in [
    ("recording_min", "Recording length (min)", 1), ("baseline_s", "Baseline duration (s)", 1), ("gap_before_process_min", "Training interval (min)", 1),
    ("process_min", "Whole process (min)", 1), ("n_assemblies", "Assemblies completed", 0), ("assembly_median_s", "Median assembly duration (s)", 0)]])
main = {n: stats([rho(p, "main cleaning", n) for p in IDS]) for n in INDICATORS}
main = {"Assembly duration": stats([num(S[p]["duration_rho"]) for p in IDS]), **main}
write_table("trend_summary", "lrrrrr", [r"Measure & $n$ & Decrease & Increase & Median $\rho$ & $p$ \\"],
            [f"{n} & {r['n']} & {r['decrease']} & {r['increase']} & {tex(r['median'])} & {tex_p(r['p'])}" for n, r in main.items()])
T = trends.set_index(["indicator", "condition"])
write_table("normalisation", "lrrrrrr", [r"& \multicolumn{3}{c}{Log power} & \multicolumn{3}{c}{Relative power} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Indicator & Same dir. & Rank corr. & $|\Delta\rho|$ & Same dir. & Rank corr. & $|\Delta\rho|$ \\"],
            [f"{n} & " + " & ".join(f"{T.loc[(n, c), 'same direction %']:.0f}\\% & {T.loc[(n, c), 'rank correlation with main']:.2f} & {T.loc[(n, c), 'median |difference in rho|']:.2f}"
                                   for c in ("log power", "relative power")) for n in INDICATORS])
SYMBOL = {"Frontal theta": r"frontal $\theta$", "Parietal alpha": r"parietal $\alpha$", "Occipital alpha": r"occipital $\alpha$",
          "Theta/alpha ratio": r"$\theta/\alpha$ ratio", "Engagement index": "engagement index", "Fatigue index": "fatigue index"}
columns = {"main cleaning": "Main", "code 1 only": "Code 1", "stricter muscle limit": r"Muscle $3\times$", "blinks kept at F3/F4": "Blinks kept",
           "blinks excluded at all electrodes": "No blinks", "no cleaning": "No cleaning"}
changed_in = {c: sum(any(np.isfinite([rho(p, c, n), rho(p, "main cleaning", n)]).all() and np.sign(rho(p, c, n)) != np.sign(rho(p, "main cleaning", n)) for n in INDICATORS) for p in IDS) for c in CHECKS}
write_table("robustness", "lrrrrrr", ["Indicator & " + " & ".join(columns.values()) + r" \\"],
            [f"{n} & " + " & ".join(tex(T.loc[(n, c), "median"]) + ("$^{*}$" if T.loc[(n, c), "p"] < 0.05 else "") for c in columns) for n in INDICATORS]
            + [r"\addlinespace Participants changed & -- & " + " & ".join(str(changed_in[c]) for c in list(columns)[1:])])
write_table("modality", "lrrrrr", [r"Measure & None & Audio & Move\_A & Move\_B & $p$ \\"],
            [f"{r['measure']} & " + " & ".join(f"${r[m].split(' ')[0]}$ {r[m].split(' ')[1]}" for m in MODALITIES) + f" & {r['Kruskal-Wallis p']:.2f}" for r in modality.to_dict("records")])
MODNAME = {"NoSecondary": "None", "Audio": "Audio", "Move_A": r"Move\_A", "Move_B": r"Move\_B"}
write_table("electrodes", "llll", [r"Participant & Secondary task & Unavailable electrodes & Missing indicators \\"],
            [f"{LABEL[p]} & {MODNAME[MOD[p]]} & {', '.join(e for e in ELECTRODES if not usable.loc[p, e]) or '--'} & "
             + (", ".join(SYMBOL[n] for n in missing[p]) or "--") for p in IDS])
event_name = lambda e: e.replace("assembly_", "assembly ").replace("_", ", ")  # noqa: E731
problem_name = {"EEG marker missing": "marker missing", "EEG marker made with the wrong key": "wrong key", "extra start marker": "extra start", "extra end marker": "extra end"}
action_name = {"corrected tag used": "tag time used", "EEG marker time used": "marker time used", "ignored": "ignored"}
write_table("marker_report", "lrlll", [r"Participant & Time (s) & Event & Problem & Action \\"],
            [f"{r['participant']} & {r['time_s']:.0f} & {event_name(r['event'])} & "
             + problem_name.get(r["problem"], r["problem"].replace("EEG marker +", "marker ").replace("from the corrected tag", "after the tag")) + f" & {action_name[r['action']]}"
             for r in markers.to_dict("records")])
(OUT / "report_numbers.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

# 6. Figures for the thesis ----------------------------------------------------------------------------------------------
rng = np.random.default_rng(0)


def strip(ax, y, values, color, height=0.12, jitter=0.07, size=11, label=None, bar=None):
    v = np.array([x for x in values if np.isfinite(x)])
    ax.scatter(v, y + rng.uniform(-jitter, jitter, len(v)), s=size, color=color, alpha=0.5, lw=0, label=label)
    ax.plot([np.median(v)] * 2, [y - height, y + height], color=bar or color, lw=2.2, solid_capstyle="butt")
    ax.text(1.07, y, f"{(v < 0).sum()} ↓  {(v > 0).sum()} ↑", va="center", fontsize=7.5, color=color if bar is None else INK2)


def finish(ax, names, xlabel, legend=0):
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(range(len(names)), names[::-1])
    ax.set_xlim(-1.05, 1.38)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel(xlabel)
    if legend:
        ax.legend(loc="lower center", bbox_to_anchor=(0.43, 1.0), ncol=legend, frameon=False, fontsize=8, markerscale=1.8, handletextpad=0.2)


# assembly duration
asm["relative"] = relative
fig, ax = plt.subplots(figsize=(6.3, 3.4))
for _, g in asm.groupby("participant"):
    ax.plot(g["assembly"], g["relative"], color=GREY, lw=0.8, alpha=0.6)
q = by_number_of.agg(median="median", q1=lambda v: v.quantile(0.25), q3=lambda v: v.quantile(0.75), n="size")
q = q[q["n"] >= 10]
ax.fill_between(q.index, q["q1"], q["q3"], color=BLUE, alpha=0.18, lw=0)
ax.plot(q.index, q["median"], color=BLUE, lw=2)
ax.axhline(100, color=INK2, lw=0.8, ls=":")
ax.text(q.index[-1] + 0.4, q["median"].iloc[-1] - 3, "Group median\n(band: IQR)", color=INK, va="top", fontsize=8)
ax.text(0.99, 0.97, "Thin lines: participants", transform=ax.transAxes, color=INK2, fontsize=8, va="top", ha="right")
ax.set(xlabel="Assembly number", ylabel="Duration (% of the participant's median)", xlim=(0.5, asm["assembly"].max() + 0.5))
fig.tight_layout()
fig.savefig(FIG_DIR / "group_assembly_duration.pdf")
plt.close(fig)

# trends, main analysis
fig, ax = plt.subplots(figsize=(6.3, 3.6))
names = ["Assembly duration"] + INDICATORS
for i, n in enumerate(names):
    strip(ax, len(names) - 1 - i, [num(S[p]["duration_rho"]) if n == "Assembly duration" else rho(p, "main cleaning", n) for p in IDS], BLUE, 0.3, 0.18, 14, bar=INK)
finish(ax, names, "Spearman ρ with assembly number (dots: participants; bars: medians)")
fig.tight_layout()
fig.savefig(FIG_DIR / "group_trend_rho.pdf")
plt.close(fig)

# normalisation methods
fig, ax = plt.subplots(figsize=(6.3, 4.4))
for i, n in enumerate(INDICATORS):
    for j, ((cond, label), col) in enumerate(zip(METHODS.items(), [BLUE, ORANGE, GREEN])):
        strip(ax, len(INDICATORS) - 1 - i + 0.27 - 0.27 * j, [rho(p, cond, n) for p in IDS], col, 0.11, 0.07, 9, label if i == 0 else None)
finish(ax, INDICATORS, "Spearman ρ with assembly number (dots: participants; bars: medians)", 3)
fig.tight_layout()
fig.savefig(FIG_DIR / "group_normalisation_rho.pdf")
plt.close(fig)

# assembly duration vs indicators
fig, ax = plt.subplots(figsize=(6.3, 3.7))
for i, n in enumerate(INDICATORS):
    for j, (key, label, col) in enumerate([("duration_indicator_rho", "Raw ρ", "#8c8c8c"), ("duration_indicator_partial_rho", "Partial ρ (assembly number removed)", BLUE)]):
        strip(ax, len(INDICATORS) - 1 - i + 0.18 - 0.36 * j, [num(S[p][key][n]) for p in IDS], col, 0.14, 0.09, 10, label if i == 0 else None)
finish(ax, INDICATORS, "Spearman ρ between assembly duration and indicator", 2)
fig.tight_layout()
fig.savefig(FIG_DIR / "group_duration_link.pdf")
plt.close(fig)

# electrode availability
cmap = LinearSegmentedColormap.from_list("blues", ["#f2f7fd", "#9cc3f0", BLUE, "#0f4c97"])
fig, ax = plt.subplots(figsize=(6.3, 7.4))
im = ax.imshow(retained.to_numpy(float), cmap=cmap, vmin=0, vmax=100, aspect="auto")
for r, c in zip(*np.nonzero(~usable.to_numpy(bool))):
    ax.text(c, r, "×", ha="center", va="center", color=ORANGE, fontsize=10, fontweight="bold")
ax.set_xticks(range(len(ELECTRODES)), ELECTRODES)
ax.set_yticks(range(len(IDS)), [LABEL[p] for p in IDS], fontsize=7)
ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0)
for side in ax.spines.values():
    side.set_visible(False)
for x in (1.5, 5.5):
    ax.axvline(x, color="white", lw=3)
counts = (~usable).sum()
ax.set_xlabel("Unavailable in: " + "   ".join(f"{e} {counts[e]}" for e in ELECTRODES), fontsize=8, color=INK2)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("Process retained after cleaning (%)")
cb.outline.set_visible(False)
fig.tight_layout()
fig.savefig(FIG_DIR / "group_electrode_usability.pdf")
plt.close(fig)

# evolution by secondary task: assembly values minus the participant's mean over the session
measures = {"Assembly duration": "s", **{n: "% vs rest" for n in INDICATORS}}
centred = asm.rename(columns={"duration_s": "Assembly duration"}).copy()
centred["modality"] = centred["participant"].map(MOD)
for n in measures:
    centred[n] -= centred.groupby("participant")[n].transform("mean")
fig, axes = plt.subplots(4, 2, figsize=(6.3, 8.2), sharex=True)
for ax, (n, unit) in zip(axes.flat, measures.items()):
    for m in MODALITIES:
        g = centred[centred["modality"] == m].groupby("assembly")[n]
        med = g.median()[g.count() >= 5]
        ax.plot(med.index, med, color=MOD_COLOR[m], lw=1.6)
    ax.axhline(0, color=INK2, lw=0.6, ls=":")
    ax.set_title(f"{n} ({unit}, centred)", fontsize=8, loc="left")
axes.flat[-1].axis("off")
for ax in (axes[3, 0], axes[2, 1]):
    ax.set_xlabel("Assembly number")
    ax.xaxis.set_tick_params(labelbottom=True)
names = {"NoSecondary": "None", "Audio": "Audio", "Move_A": "Move_A", "Move_B": "Move_B"}
axes.flat[-1].legend([plt.Line2D([], [], color=MOD_COLOR[m], lw=1.8) for m in MODALITIES],
                     [f"{names[m]} (n = {sum(MOD[p] == m for p in IDS)})" for m in MODALITIES], loc="center", frameon=False, title="Secondary task")
fig.tight_layout()
fig.savefig(FIG_DIR / "group_modality_evolution.pdf")
plt.close(fig)

# 7. Standardised plots: one page per measure, all participants with the same axes, grouped by secondary task ----------------
order = sorted(IDS, key=lambda p: (MODALITIES.index(MOD[p]), p))
for old in (OUT / "plots").glob("per_participant_*.pdf"):
    old.unlink()
for n, unit in measures.items():
    fig, axes = plt.subplots(7, 6, figsize=(11.7, 13), sharex=True, sharey=True)
    lim = np.nanpercentile(np.abs(centred[n]), 95)
    for ax, p in zip(axes.flat, order):
        g = centred[centred["participant"] == p]
        ax.plot(g["assembly"], g[n], color=MOD_COLOR[MOD[p]], lw=1, marker="o", ms=2)
        ax.axhline(0, color=INK2, lw=0.5, ls=":")
        r = S[p]["duration_rho"] if n == "Assembly duration" else S[p]["trend_rho"]["main cleaning"][n]
        ax.set_title(f"{LABEL[p]} · {names[MOD[p]]} · " + ("not available" if r is None else f"ρ {r:+.2f}"), fontsize=7)
    for ax in axes.flat[len(order):]:
        ax.axis("off")
    axes.flat[0].set_ylim(-lim, lim)
    fig.suptitle(f"{n}: assembly values minus the participant's mean ({unit}), grouped by secondary task", fontsize=10, y=0.995)
    fig.supxlabel("Assembly number", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / f"per_participant_{n.replace('/', '_').replace(' ', '_').lower()}.pdf")
    plt.close(fig)
print("written:", OUT, "and", FIG_DIR)
