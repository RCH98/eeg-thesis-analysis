"""Group tables and figures of the skin conductance (EDA) and pulse (PPG) analysis, and comparison of the signals.

Reads   */outputs/wristband_<ID>.json, wristband_<ID>.csv, wristband_windows_<ID>.csv   (written by wristband.py)
        group_results/wristband_known_truth.csv                                       (written by wristband_known_truth.py)
        */outputs/summary_<ID>.json, assemblies_<ID>.csv                              (EEG notebooks)
Writes  group_results/wristband_*.csv, signal_sensitivity.csv, plots/wristband_*.pdf,
        group_results/wristband_numbers.txt (every number quoted in the thesis),
        thesis/tables/wristband_*.tex, signal_sensitivity.tex and thesis/figures/wristband_*.pdf, signal_sensitivity.pdf
Usage   python3 tools/wristband_group.py

Same statistics as group_analysis.py: one coefficient per participant, summarised by sign counts, the median and a Wilcoxon
signed-rank test against zero, without correction for multiple comparisons. Participants are labelled P01-P38.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, rankdata, spearmanr, theilslopes, wilcoxon

import wristband as W

ALGORITHM_11_8 = {"03", "13", "16", "17", "18", "19", "20", "23", "24", "32", "35", "38"}    # version in the raw files (wristband_check.py); 13.6 in the others
OUT, TAB_DIR, FIG_DIR = W.PROJECT / "group_results", W.PROJECT.parent / "thesis" / "tables", W.PROJECT.parent / "thesis" / "figures"
MEASURES, EEG = W.MEASURES, W.EEG_INDICATORS
USED = ["EDA level", "SCR rate", "SCR amplitude", "Heart rate"]          # RMSSD is not available per assembly
MODALITIES = ["NoSecondary", "Audio", "Move_A", "Move_B"]
MODNAME = {"NoSecondary": "None", "Audio": "Audio", "Move_A": r"Move\_A", "Move_B": r"Move\_B"}
BLUE, ORANGE, GREEN, GREY, INK, INK2 = "#257de0", "#f47230", "#2e9e6a", "#b8b8b8", "#191919", "#666666"
MOD_COLOR = dict(zip(MODALITIES, [INK2, BLUE, ORANGE, GREEN]))
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def load(pattern, reader):
    return {f.stem.split("_")[-1]: reader(f) for f in sorted(W.PROJECT.glob(f"*/outputs/{pattern}"))}


read_json = lambda f: json.loads(f.read_text(encoding="utf-8"))  # noqa: E731
S = load("wristband_*.json", read_json)
E = load("summary_*.json", read_json)
ASM = load("wristband_[0-9]*.csv", pd.read_csv)
WIN = load("wristband_windows_*.csv", pd.read_csv)
EEG_ASM = load("assemblies_*.csv", pd.read_csv)
IDS = sorted(S)
assert IDS == sorted(E) == sorted(ASM) == sorted(WIN) == sorted(W.PARTICIPANTS), "outputs of some participants are missing"
LABEL = {p: f"P{p[:2]}" for p in IDS}
secondary = pd.read_excel(W.DATA_ROOT / "tipo secondary.xlsx")
MOD = {p: dict((int(str(a).strip().lstrip("P")), b) for a, b in zip(secondary.iloc[:, 0], secondary.iloc[:, 1]))[int(p[:2])] for p in IDS}
report = []


def say(*text):
    line = " ".join(str(x) for x in text)
    print(line)
    report.append(line)


def num(v):
    return np.nan if v is None else float(v)


def values_of(get):
    return np.array([num(get(p)) for p in IDS])


def stats(values):
    v = np.array([x for x in values if np.isfinite(x)])
    return {"n": len(v), "decrease": int((v < 0).sum()), "increase": int((v > 0).sum()), "median": float(np.median(v)) if len(v) else np.nan,
            "p": float(wilcoxon(v)[1]) if len(v) > 5 else np.nan}


def show(st, digits=2):
    return f"n {st['n']}, {st['decrease']} down / {st['increase']} up, median {st['median']:+.{digits}f}, p {st['p']:.2g}"


def spread(values, digits=1):
    v = pd.Series([x for x in values if np.isfinite(x)], dtype=float)
    return f"median {v.median():.{digits}f}, IQR {v.quantile(.25):.{digits}f}-{v.quantile(.75):.{digits}f}, range {v.min():.{digits}f}-{v.max():.{digits}f} (n {len(v)})"


def trend(p, m, condition="main"):
    return num(S[p]["trend"][condition].get(m))


def rank_biserial(v):
    """Matched-pairs rank-biserial correlation: +1 if all participants change upwards, -1 if all change downwards."""
    v = v[v != 0]
    r = rankdata(np.abs(v))
    return (r[v > 0].sum() - r[v < 0].sum()) / r.sum() if len(v) else np.nan


# 1. Data quality ---------------------------------------------------------------------------------------------------------------
n_assemblies = sum(len(t) for t in ASM.values())
say(f"== Data quality ({len(IDS)} participants, {n_assemblies} assemblies)")
say("missing data inside baseline or process (s):", {LABEL[p]: {k: v for k, v in S[p]["missing_s"].items() if v["baseline"] or v["process"]} for p in IDS if any(v["baseline"] or v["process"] for v in S[p]["missing_s"].values())})
say("minutes worn before the baseline:", spread(values_of(lambda p: S[p]["minutes_before_baseline"])), "| below 5 min:", [LABEL[p] for p in IDS if S[p]["minutes_before_baseline"] < 5],
    "| above 30 min:", sum(S[p]["minutes_before_baseline"] >= 30 for p in IDS))
say("minutes worn before the first assembly:", spread(values_of(lambda p: S[p]["minutes_before_process"])), "| assemblies started within 30 min of wear:", sum(int((t["minutes since start"] < 30).sum()) for t in ASM.values()))
for part in ("baseline", "process"):
    say(f"skin temperature, {part}:", spread(values_of(lambda p: S[p]["temperature"][part])), "| hand motion (g):", spread(values_of(lambda p: S[p]["motion"][part]), 3),
        "| EDA below 0.05 µS, more than half of the time:", [LABEL[p] for p in IDS if S[p]["below_contact_pct"][part] > 50])
say("skin temperature warmer in the process than at rest:", sum(S[p]["temperature"]["process"] > S[p]["temperature"]["baseline"] for p in IDS), "| hand still (<0.05 g), % of the process:", spread(values_of(lambda p: S[p]["motion"]["still_pct"])),
    "| rest windows below 0.05 g %:", round(100 * np.mean(np.concatenate([w.loc[w["segment"] == "baseline", "motion"].dropna() < W.STILL_G for w in WIN.values()])), 1))
clean = {m: values_of(lambda p: S[p]["clean_process_pct"][m]) for m in ("EDA level", "Heart rate", "RMSSD")}
rest_s = {m: values_of(lambda p: S[p]["clean_baseline_s"][m]) for m in clean}
for m in clean:
    say(f"{m}: clean process %: {spread(clean[m])} | clean baseline s: {spread(rest_s[m], 0)} | baseline below 60 s: {[LABEL[p] for p, v in zip(IDS, rest_s[m]) if v < W.MIN_BASELINE_S]}")
low = values_of(lambda p: num(S[p]["rest"]["EDA level"]))
say("EDA level at rest (µS):", spread(low, 2), "| below 0.5 µS:", int((low < 0.5).sum()), "| no response at rest:", sum(S[p]["rest"]["SCR rate"] == 0 for p in IDS), "| process level (µS):", spread(values_of(lambda p: S[p]["process"]["EDA level"]), 2))
say("responses per minute, process:", spread(values_of(lambda p: S[p]["process"]["SCR rate"])), "| fewer than 1 per min:", [LABEL[p] for p in IDS if num(S[p]["process"]["SCR rate"]) < 1])
say("no EDA at all:", [LABEL[p] for p in IDS if S[p]["valid_assemblies"]["EDA level"] == 0], "| rate constant at zero:", [LABEL[p] for p in IDS if S[p]["valid_assemblies"]["SCR rate"] and not np.isfinite(trend(p, "SCR rate"))])
valid = {m: sum(S[p]["valid_assemblies"][m] for p in IDS) for m in MEASURES}
say("valid assemblies:", {m: f"{v} ({100 * v / n_assemblies:.0f}%)" for m, v in valid.items()})
has_trend = {m: [p for p in IDS if S[p]["valid_assemblies"][m] >= len(ASM[p]) / 2] for m in MEASURES}
say("participants with values in at least half of the assemblies:", {m: len(v) for m, v in has_trend.items()}, "| missing heart rate:", [LABEL[p] for p in IDS if p not in has_trend["Heart rate"]],
    "| RMSSD:", [LABEL[p] for p in has_trend["RMSSD"]])

w = pd.concat([t.assign(id=p) for p, t in WIN.items()], ignore_index=True)
work, rest = w[w["segment"] == "process"], w[w["segment"] == "baseline"]
say("windows accepted for the heart rate with the published band (0.5-8 Hz) and with the band used (0.67-8 Hz), median over the participants, %:",
    {k: (round(float(np.median([S[p]["accepted_published_band_pct"][k] for p in IDS])), 1), round(float(np.median([100 * WIN[p].loc[WIN[p]["segment"] == k, "hr_ok"].mean() for p in IDS])), 1)) for k in ("baseline", "process")})
say("heart rate, own minus device beats in accepted windows (bpm):", spread(values_of(lambda p: S[p]["hr_difference_device"]), 2), "| within 5 bpm, % of accepted windows, rest:",
    spread(values_of(lambda p: S[p]["hr_agreement_5bpm_pct"].get("baseline"))), "process:", spread(values_of(lambda p: S[p]["hr_agreement_5bpm_pct"].get("process"))))
pairs = pd.concat([t[["Heart rate"]].assign(device=WIN[p][WIN[p]["hr_ok"]].groupby("assembly")["hr_device"].median().reindex(t["assembly"]).to_numpy()) for p, t in ASM.items()]).dropna()
d = pairs["Heart rate"] - pairs["device"]
say(f"assembly heart rate, own vs device in the same windows: n {len(d)}, median difference {d.median():+.2f} bpm, 95% of |differences| below {d.abs().quantile(.95):.1f} bpm, correlation {pairs.corr().iloc[0, 1]:.3f}")
truth = pd.read_csv(OUT / "wristband_known_truth.csv")
ok = truth[truth["plausible"] & (truth["pulse_r"] >= W.MIN_PULSE_R)]
g = truth.assign(block=truth.groupby("participant").cumcount() // 20)
e = np.array([q.loc[k, "hr"].median() - q.loc[k, "true_hr"].median() for _, q in g.groupby(["participant", "block"]) for k in [q["plausible"] & (q["pulse_r"] >= W.MIN_PULSE_R)] if k.sum() >= 3])
say(f"known truth: {len(truth)} windows of {truth['participant'].nunique()} participants; heart rate from the accepted ones among 20 windows (n {len(e)}): median error {np.median(e):+.2f} bpm, 95% of |errors| below {np.quantile(np.abs(e), .95):.1f} bpm; single windows more than 5 bpm wrong: {100 * (ok['hr'] - ok['true_hr']).abs().gt(5).mean():.0f}%")

# RMSSD against the limit on the pulse shape
rms = lambda q, k="": np.sqrt(q[f"{k}ssd"].sum() / q[f"{k}n_differences"].sum()) if len(q) else np.nan  # noqa: E731
rows = []
for limit in (0.86, 0.90, 0.95, 0.97, 0.98):
    t = truth[truth["plausible"] & (truth["pulse_r"] >= limit)]
    a, b = work[work["plausible"] & (work["pulse_r"] >= limit)], rest[rest["plausible"] & (rest["pulse_r"] >= limit)]
    ratio = [rms(a[a["id"] == p]) / rms(b[b["id"] == p]) for p in IDS if min((a["id"] == p).sum(), (b["id"] == p).sum()) * W.WINDOW_S >= W.MIN_BASELINE_S]
    count = a.dropna(subset=["assembly"]).groupby(["id", "assembly"]).size()
    rows.append({"limit": limit, "known truth: accepted %": 100 * len(t) / len(truth), "known truth: measured/true": rms(t) / rms(t, "true_"), "rest: accepted %": 100 * len(b) / len(rest),
                 "work: accepted %": 100 * len(a) / len(work), "work/rest": np.median(ratio), "participants": len(ratio), "assemblies with 30 s %": 100 * (count * W.WINDOW_S >= W.MIN_ASSEMBLY_S).sum() / n_assemblies})
rmssd = pd.DataFrame(rows)
rmssd.to_csv(OUT / "wristband_rmssd_quality.csv", index=False)
say("\nRMSSD against the limit on the pulse shape\n" + rmssd.round(2).to_string(index=False))
say("window RMSSD and hand motion within the assemblies (heart-rate rule):", show(stats(values_of(lambda p: S[p]["motion_coupling"]["RMSSD, heart rate rule"]))))
rows = []
for p in IDS:
    s = S[p]
    reasons = []
    if s["below_contact_pct"]["process"] > 90:
        reasons.append("no contact")
    elif s["clean_baseline_s"]["EDA level"] < W.MIN_BASELINE_S:
        reasons.append("no EDA baseline")
    if p not in has_trend["Heart rate"]:
        reasons.append("pulse disturbed by motion")
    rows.append({"participant": LABEL[p], "folder": p, "secondary task": MOD[p], "minutes worn before baseline": s["minutes_before_baseline"], "EDA baseline s": s["clean_baseline_s"]["EDA level"],
                 "EDA process %": s["clean_process_pct"]["EDA level"], "EDA level rest": s["rest"]["EDA level"], "EDA level process": s["process"]["EDA level"], "SCR rate process": s["process"]["SCR rate"],
                 "HR process %": s["clean_process_pct"]["Heart rate"], "HR rest": s["rest"]["Heart rate"], "HR process": s["process"]["Heart rate"],
                 **{f"valid assemblies: {m}": f"{s['valid_assemblies'][m]}/{len(ASM[p])}" for m in MEASURES}, "problem": "; ".join(reasons) or "none"})
quality = pd.DataFrame(rows)
quality.to_csv(OUT / "wristband_quality.csv", index=False)

# 2. Level relative to rest and trends -------------------------------------------------------------------------------------------
say("\n== Level during the process relative to rest (%; SCR rate: responses per minute)")
level = {m: stats(values_of(lambda p: S[p]["level"][m])) for m in MEASURES}
pair = {m: np.array([(num(S[p]["rest"][m]), num(S[p]["process"][m])) for p in IDS]) for m in MEASURES}
pair = {m: v[np.isfinite(v).all(1)] for m, v in pair.items()}                       # participants with both values
for m in MEASURES:
    say(f"   {m}, same participants (n {len(pair[m])}): median rest {np.median(pair[m][:, 0]):.2f}, process {np.median(pair[m][:, 1]):.2f}, difference {np.median(pair[m][:, 1] - pair[m][:, 0]):+.2f}")
for m in MEASURES:
    say(f"   {m}: {show(level[m], 1)}, rest {spread(values_of(lambda p: S[p]['rest'][m]), 2)}, process {spread(values_of(lambda p: S[p]['process'][m]), 2)}")
for key, label in (("level_still_hand", "hand still (<0.05 g)"), ("level_after_30_min", "assemblies after 30 min of wear")):
    for m in S[IDS[0]][key]:
        say(f"   {m}, {label}: {show(stats(values_of(lambda p: S[p][key][m])), 1)}")
still = {}
for m in ("EDA level", "SCR rate", "Heart rate"):
    both = np.array([(num(S[p]["level"][m]), num(S[p]["level_still_hand"][m])) for p in IDS])
    both = both[np.isfinite(both).all(1)]
    still[m] = both
    say(f"   {m}, same participants (n {len(both)}): all windows {np.median(both[:, 0]):+.1f}, hand still {np.median(both[:, 1]):+.1f}, difference p {wilcoxon(both[:, 0] - both[:, 1])[1]:.2g}")

say("\n== Trends over the assemblies (rho with assembly number)")
rows = []
for condition in S[IDS[0]]["trend"]:
    for m in [*MEASURES, "Hand motion", "Skin temperature"]:
        v = values_of(lambda p: S[p]["trend"][condition].get(m))
        if np.isfinite(v).sum() > 5:
            main = values_of(lambda p: S[p]["trend"]["main"].get(m))
            k = np.isfinite(v) & np.isfinite(main)
            rows.append({"measure": m, "condition": condition, **stats(v), "median |rho|": np.nanmedian(np.abs(v)), "direction changes": int((np.sign(v[k]) != np.sign(main[k])).sum()), "compared": int(k.sum())})
            say(f"   {m} [{condition}]: {show(rows[-1])}, |rho| {rows[-1]['median |rho|']:.2f}, direction changes {rows[-1]['direction changes']} of {rows[-1]['compared']}")
trends = pd.DataFrame(rows)
trends.round(4).to_csv(OUT / "wristband_trends.csv", index=False)
T = trends.set_index(["measure", "condition"])
subset = lambda keep, m, c="main": show(stats([trend(p, m, c) for p in IDS if keep(p)]))  # noqa: E731
say("   EDA level, participants with at least 1 response per min:", subset(lambda p: num(S[p]["process"]["SCR rate"]) >= 1, "EDA level"), "| second half:", subset(lambda p: num(S[p]["process"]["SCR rate"]) >= 1, "EDA level", "second half"))
say("   EDA level, participants with a valid baseline:", subset(lambda p: S[p]["clean_baseline_s"]["EDA level"] >= W.MIN_BASELINE_S, "EDA level"))
for m, column in (("own beats", "Heart rate"), ("beats of the device", "Heart rate, device")):
    half = lambda p, c=column: W.spearman(*(ASM[p][k].to_numpy(float)[len(ASM[p]) // 2:] for k in ("assembly", c))) if p in has_trend["Heart rate"] else np.nan  # noqa: E731
    say(f"   heart rate, {m}, second half: {show(stats([half(p) for p in IDS]))} | assembly duration, number removed:",
        show(stats([W.partial_spearman(*(ASM[p][k].to_numpy(float) for k in ("duration_s", column, "assembly"))) if p in has_trend["Heart rate"] else np.nan for p in IDS])))
slope = []
for p in IDS:
    t, half = ASM[p], np.arange(len(ASM[p])) >= len(ASM[p]) // 2
    if np.isfinite(trend(p, "Heart rate", "second half")):
        k = half & t["Heart rate"].notna().to_numpy()
        slope.append(40 * theilslopes(t["Heart rate"][k], t["start_s"][k] / 60)[0])
say(f"   heart rate, change over 40 min in the second half (robust line, bpm): {show(stats(slope), 1)}")
quiet = work[work["motion"] < W.STILL_G]
say(f"   windows with a still hand: {len(quiet)}, inside an assembly {100 * quiet['assembly'].notna().mean():.0f}% (all windows of the process: {100 * work['assembly'].notna().mean():.0f}%)")
x, y = values_of(lambda p: trend(p, "Skin temperature")), values_of(lambda p: trend(p, "EDA level"))
k = np.isfinite(x) & np.isfinite(y)
say(f"   between participants, trend of EDA level vs trend of skin temperature: rho {spearmanr(x[k], y[k])[0]:+.2f}, p {spearmanr(x[k], y[k])[1]:.2g}, n {k.sum()}")
warm = np.array([S[p]["temperature"]["process"] - S[p]["temperature"]["baseline"] for p in IDS])
change = np.array([np.log(num(S[p]["process"]["EDA level"]) / num(S[p]["rest"]["EDA level"])) for p in IDS])
k = np.isfinite(change)
worn = values_of(lambda p: S[p]["minutes_before_baseline"])
say(f"   between participants, log EDA level process/rest vs minutes worn before the baseline: rho {spearmanr(worn[k], change[k])[0]:+.2f}, p {spearmanr(worn[k], change[k])[1]:.2g}")
say(f"   between participants, log EDA level process/rest vs level at rest: rho {spearmanr(low[k], change[k])[0]:+.2f}, p {spearmanr(low[k], change[k])[1]:.2g}; vs warming of the skin: rho {spearmanr(warm[k], change[k])[0]:+.2f}, p {spearmanr(warm[k], change[k])[1]:.2g}")
say("   hand motion vs assembly duration:", show(stats(values_of(lambda p: S[p]["motion_duration"]))))
say("   hand motion between the windows of the same assembly:", {m: show(stats(values_of(lambda p: S[p]["motion_coupling"][m]))) for m in ("EDA level", "SCR rate", "Heart rate")})
lag = np.arange(-10 * W.EDA_HZ, 10 * W.EDA_HZ + 1) / W.EDA_HZ
L = np.array([[num(v) for v in S[p]["motion_lag_rho"]] for p in IDS if S[p]["motion_lag_rho"]])
peak = lag[L.argmax(1)]
say(f"   size of EDA changes vs hand motion: {len(L)} participants, largest at a delay within ±0.5 s in {int((np.abs(peak) <= 0.5).sum())}, median rho {np.median(L[:, lag == 0]):.2f} at 0 s, {np.median(L[:, lag == 3]):.2f} at 3 s, {np.median(L[:, lag == -5]):.2f} at -5 s")

# 3. Assembly duration, EEG, secondary task ----------------------------------------------------------------------------------------
say("\n== Assembly duration vs wristband measures")
rows = []
for m in USED:
    for kind in ("raw", "assembly number removed", "assembly number and motion removed"):
        rows.append({"measure": m, "coefficient": kind, **stats(values_of(lambda p: S[p]["duration"][m][kind]))})
        say(f"   {m} [{kind}]: {show(rows[-1])}")
duration = pd.DataFrame(rows).set_index(["measure", "coefficient"])
duration.round(4).to_csv(OUT / "wristband_duration.csv")
say("\n== Wristband measures vs EEG indicators, across the assemblies of each participant")
rows = []
for m in USED:
    for n in EEG:
        for kind in ("raw", "assembly number removed"):
            rows.append({"measure": m, "indicator": n, "coefficient": kind, **stats(values_of(lambda p: S[p]["eeg"][m][n][kind]))})
            say(f"   {m} - {n} [{kind}]: {show(rows[-1])}")
eeg = pd.DataFrame(rows).set_index(["measure", "indicator", "coefficient"])
eeg.round(4).to_csv(OUT / "wristband_eeg.csv")
for kind in ("raw", "assembly number removed"):
    q = eeg.xs(kind, level="coefficient")
    say(f"   [{kind}] p < 0.05 in {int((q['p'] < 0.05).sum())} of {len(q)} pairs, largest |median rho| {q['median'].abs().max():.2f}")
say("\n== Wristband measures vs the EEG bands, one by one (assembly number removed)")
BANDS_ASM = load("bands_*.csv", pd.read_csv)
rows = []
for m in USED:
    for c in [c for c in BANDS_ASM[IDS[0]].columns if c != "assembly"]:
        get = lambda p, *others: W.partial_spearman(ASM[p][m].to_numpy(float), BANDS_ASM[p][c].to_numpy(float), ASM[p]["assembly"].to_numpy(float), *others)  # noqa: B023,E731
        rows.append({"measure": m, "band": c.split()[0], "region": c.split()[1], **stats(values_of(get)),
                     **{f"motion removed: {k}": v for k, v in stats(values_of(lambda p: get(p, ASM[p]["motion"].to_numpy(float)))).items()}})  # noqa: B023
bands = pd.DataFrame(rows)
order_p = bands["p"].rank(method="first")
bands["p corrected"] = [min(1.0, min(bands["p"][j] * len(bands) / order_p[j] for j in bands.index if order_p[j] >= order_p[i])) for i in bands.index]      # Benjamini-Hochberg
bands.round(4).to_csv(OUT / "wristband_eeg_bands.csv", index=False)
say(f"   p < 0.05 in {int((bands['p'] < 0.05).sum())} of {len(bands)} pairs ({0.05 * len(bands):.0f} expected by chance); after correction for the number of tests: {int((bands['p corrected'] < 0.05).sum())}, smallest corrected p {bands['p corrected'].min():.3f}; largest |median| {bands['median'].abs().max():.2f}")
for r in bands.sort_values("p").head(12).to_dict("records"):
    say(f"   {r['measure']} - {r['band']} {r['region']}: {show(r)}, corrected p {r['p corrected']:.3f} | motion removed: median {r['motion removed: median']:+.2f}, p {r['motion removed: p']:.3g}")
bands = bands.set_index(["measure", "band", "region"])
say("\n== Secondary task")
rows = []
measures = {**{f"Trend: {m}": (lambda p, m=m: trend(p, m)) for m in [*USED, "Hand motion", "Skin temperature"]}, **{f"Level: {m}": (lambda p, m=m: num(S[p]["level"][m])) for m in USED},
            "Hand motion (g)": lambda p: S[p]["motion"]["process"], "Heart rate, clean process %": lambda p: S[p]["clean_process_pct"]["Heart rate"], "EDA, clean process %": lambda p: S[p]["clean_process_pct"]["EDA level"],
            "Skin temperature at rest": lambda p: S[p]["temperature"]["baseline"]}
for name, get in measures.items():
    groups = {m: [get(p) for p in IDS if MOD[p] == m and np.isfinite(get(p))] for m in MODALITIES}
    rows.append({"measure": name, **{m: np.median(v) if v else np.nan for m, v in groups.items()}, **{f"n {m}": len(v) for m, v in groups.items()}, "p": kruskal(*groups.values())[1] if min(map(len, groups.values())) > 1 else np.nan})
modality = pd.DataFrame(rows).set_index("measure")
modality.round(4).to_csv(OUT / "wristband_modality.csv")
say(modality.round(3).to_string())
for name, get in (("heart rate, clean process %", lambda p: S[p]["clean_process_pct"]["Heart rate"]), ("heart rate vs rest %", lambda p: num(S[p]["level"]["Heart rate"])), ("trend of heart rate", lambda p: trend(p, "Heart rate"))):
    a, b = ([get(p) for p in IDS if (p[:2] in ALGORITHM_11_8) == o and np.isfinite(get(p))] for o in (True, False))
    say(f"   device algorithm 11.8 (n {len(a)}) vs 13.6 (n {len(b)}), {name}: {np.median(a):.2f} vs {np.median(b):.2f}, p {mannwhitneyu(a, b)[1]:.2f}")

# 4. Comparison of the signals ------------------------------------------------------------------------------------------------------
say("\n== Sensitivity: matched-pairs rank-biserial correlation r with 95% bootstrap interval")
rng = np.random.default_rng(0)


def effect(values):
    v = np.array([x for x in values if np.isfinite(x)])
    boot = [rank_biserial(v[rng.integers(0, len(v), len(v))]) for _ in range(2000)]
    return {"n": len(v), "r": rank_biserial(v), "low": np.nanquantile(boot, 0.025), "high": np.nanquantile(boot, 0.975), "p": wilcoxon(v)[1]}


def motion_partial(p, name):
    """Correlation between an indicator and the hand motion of the same assembly, with the assembly number removed."""
    return W.partial_spearman(ASM[p]["motion"].to_numpy(float), assembly_values(p, name), ASM[p]["assembly"].to_numpy(float))


def assembly_values(p, name):
    return (ASM[p][name] if name in ASM[p] else EEG_ASM[p][name]).to_numpy(float)


def trend_of(p, name, version):
    """Trend over the assemblies in the second half of the process, or with the hand motion of the assemblies removed."""
    number, v = ASM[p]["assembly"].to_numpy(float), assembly_values(p, name)
    if version == "second half":
        return W.spearman(number[len(v) // 2:], v[len(v) // 2:])
    return W.partial_spearman(number, v, ASM[p]["motion"].to_numpy(float))


def significant(p, name):
    v = assembly_values(p, name)
    k = np.isfinite(v)
    return spearmanr(ASM[p]["assembly"][k], v[k])[1] < 0.05


main_level = "baseline-normalised (main)"
strict_level = "baseline-normalised, stricter muscle limit"
get = {n: {"rest": lambda p, n=n: num(E[p]["process_level"][main_level][n]), "trend": lambda p, n=n: num(E[p]["trend_rho"]["main cleaning"][n]),
           "duration": lambda p, n=n: num(E[p]["duration_indicator_partial_rho"][n])} for n in EEG}
get.update({m: {"rest": lambda p, m=m: num(S[p]["level"][m]), "trend": lambda p, m=m: trend(p, m), "duration": lambda p, m=m: num(S[p]["duration"][m]["assembly number removed"])} for m in USED})
g_trend = {name: g["trend"] for name, g in get.items()}
for name, g in get.items():
    g.update({version: lambda p, n=name, v=version: trend_of(p, n, v) if np.isfinite(g_trend[n](p)) else np.nan for version in ("second half", "motion removed")})
rows = []
for name, g in get.items():
    row = {"signal": "EEG" if name in EEG else "PPG" if name == "Heart rate" else "EDA", "indicator": name}
    for aspect, f in g.items():
        row.update({f"{aspect}: {k}": v for k, v in effect([f(p) for p in IDS]).items()})
    rho = np.array([g["trend"](p) for p in IDS])
    have = [p for p, v in zip(IDS, rho) if np.isfinite(v)]
    row["trend: median |rho|"] = np.median(np.abs(rho[np.isfinite(rho)]))
    row["trend: participants with p < 0.05"] = int(sum(significant(p, name) for p in have))
    row["secondary task: p"] = kruskal(*[[g["trend"](p) for p in have if MOD[p] == m] for m in MODALITIES])[1]
    motion = np.array([motion_partial(p, name) for p in IDS])
    row.update({f"motion: {k}": v for k, v in stats(motion).items()})
    row["motion: median |rho|"] = np.nanmedian(np.abs(motion))
    rows.append(row)
    say(f"   {name}: " + "; ".join(f"{a} r {row[f'{a}: r']:+.2f} [{row[f'{a}: low']:+.2f}, {row[f'{a}: high']:+.2f}] p {row[f'{a}: p']:.2g} n {row[f'{a}: n']}" for a in g)
        + f"; |rho| {row['trend: median |rho|']:.2f}, {row['trend: participants with p < 0.05']} significant; secondary task p {row['secondary task: p']:.2f}; motion median {row['motion: median']:+.2f} p {row['motion: p']:.2g}, |rho| {row['motion: median |rho|']:.2f}")
sensitivity = pd.DataFrame(rows)
sensitivity.round(4).to_csv(OUT / "signal_sensitivity.csv", index=False)
for name in EEG:
    v = effect([num(E[p]["process_level"][strict_level][name]) for p in IDS])
    say(f"   {name}, rest vs process with the stricter muscle limit: r {v['r']:+.2f} [{v['low']:+.2f}, {v['high']:+.2f}] p {v['p']:.2g} n {v['n']}")
size = [len(ASM[p]) for p in IDS]
random_rho = lambda draw: np.mean([np.median([abs(spearmanr(np.arange(n), draw(n))[0]) for n in size]) for _ in range(200)])  # noqa: E731
say(f"   median |rho| expected without a systematic trend: {random_rho(rng.permutation):.2f} if the assemblies are independent, {random_rho(lambda n: rng.normal(size=n).cumsum()):.2f} for a random walk")


def persistence(p, name):
    """Correlation between successive assemblies after removing a straight line (0: independent values, 1: slow drift)."""
    v = assembly_values(p, name)
    k = np.isfinite(v)
    if k.mean() < W.MIN_SHARE_OF_ASSEMBLIES or np.ptp(v[k]) == 0:
        return np.nan
    x = np.full(len(v), np.nan)
    x[k] = v[k] - np.polyval(np.polyfit(np.flatnonzero(k), v[k], 1), np.flatnonzero(k))
    pair = np.isfinite(x[:-1]) & np.isfinite(x[1:])
    return np.corrcoef(x[:-1][pair], x[1:][pair])[0, 1]


lag_1 = {name: np.nanmedian([persistence(p, name) for p in IDS]) for name in get}
say("   correlation between successive assemblies, straight line removed:", {k: round(float(v), 2) for k, v in lag_1.items()})
sensitivity["lag-1 correlation"] = [lag_1[n] for n in sensitivity["indicator"]]
sensitivity.round(4).to_csv(OUT / "signal_sensitivity.csv", index=False)


# 5. LaTeX tables -------------------------------------------------------------------------------------------------------------------
def tex(v, digits=2, star=None):
    if not np.isfinite(v):
        return "--"
    v = 0.0 if abs(v) < 0.5 * 10 ** -digits else v
    return f"${v:+.{digits}f}$".replace("+0.00", "0.00") + ("$^{*}$" if star is not None and star < 0.05 else "")


def tex_p(p):
    return "--" if not np.isfinite(p) else "$<0.001$" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def write_table(name, columns, header, body):
    lines = [r"% Generated by eeg-thesis-analysis/tools/wristband_group.py: do not edit by hand", rf"\begin{{tabular}}{{{columns}}}",
             r"    \toprule", *["    " + h for h in header], r"    \midrule", *["    " + b + r" \\" for b in body], r"    \bottomrule", r"\end{tabular}"]
    (TAB_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


UNIT = {"EDA level": r"\si{\micro\siemens}", "SCR rate": r"min$^{-1}$", "SCR amplitude": r"\si{\micro\siemens}", "Heart rate": "bpm", "RMSSD": "ms"}
quartile = lambda v, d=0: "{:.{d}f} ({:.{d}f}--{:.{d}f})".format(*np.nanquantile(v, [0.5, 0.25, 0.75]), d=d)  # noqa: E731
signal_name = {"EDA level": "Skin conductance", "Heart rate": "Pulse, heart rate", "RMSSD": "Pulse, RMSSD"}
write_table("wristband_quality", "lrrrrr", [r"& Clean baseline & Clean process & \multicolumn{3}{c}{Available} \\", r"\cmidrule(lr){4-6}", r"Signal & (s) & (\%) & Level & Trend & Assemblies \\"],
            [f"{signal_name[m]} & {quartile(rest_s[m])} & {quartile(clean[m])} & {level[m]['n']} & {len(has_trend[m])} & {valid[m]} ({100 * valid[m] / n_assemblies:.0f}\\%)" for m in signal_name])
write_table("wristband_rmssd", "rrrrrr", [r"& \multicolumn{2}{c}{Known truth} & \multicolumn{3}{c}{Recordings} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
                                          r"& Accepted & Measured/ & Accepted & Process/ & Assemblies \\", r"Limit on $r$ & (\%) & true & (\%) & rest & (\%) \\"],
            [f"{r['limit']:.2f} & {r['known truth: accepted %']:.1f} & {r['known truth: measured/true']:.2f} & {r['work: accepted %']:.1f} & {r['work/rest']:.2f} & {r['assemblies with 30 s %']:.1f}" for r in rmssd.to_dict("records")])
rows = []
for m in MEASURES:
    a, digits = level[m], 0 if abs(level[m]["median"]) >= 10 else 1
    b = T.loc[(m, "main")] if (m, "main") in T.index else None
    unit = "" if m == "SCR rate" else r"\%"
    before, during = (f"{np.median(pair[m][:, k]):.{0 if m in ('Heart rate', 'RMSSD') else 2}f}" for k in (0, 1))
    rows.append(f"{m} ({UNIT[m]}) & {before} & {during} & {a['n']} & {a['decrease']}/{a['increase']} & ${a['median']:+.{digits}f}${unit} & {tex_p(a['p'])} & "
                + ("-- & -- & -- & --" if b is None else f"{int(b['n'])} & {int(b['decrease'])}/{int(b['increase'])} & {tex(b['median'])} & {tex_p(b['p'])}"))
write_table("wristband_summary", "lrrrrrrrrrr", [r"& \multicolumn{6}{c}{Process relative to rest} & \multicolumn{4}{c}{Trend over the assemblies} \\", r"\cmidrule(lr){2-7}\cmidrule(lr){8-11}",
                                                 r"Measure & Rest & Process & $n$ & $-$/$+$ & Change & $p$ & $n$ & $-$/$+$ & $\rho$ & $p$ \\"], rows)
columns = {"main": "Main", "first half": "1st half", "second half": "2nd half", "after 30 min": r"$>$30 min", "motion removed": "No motion", "quiet half": "Quiet", "temperature removed": "No temp."}
cell = lambda m, c: tex(T.loc[(m, c), "median"], 2, T.loc[(m, c), "p"]) if (m, c) in T.index else "--"  # noqa: E731
write_table("wristband_checks", "l" + "r" * len(columns), ["Measure & " + " & ".join(columns.values()) + r" \\"], [f"{m} & " + " & ".join(cell(m, c) for c in columns) for m in USED]
            + [r"\addlinespace " + f"{m} & " + " & ".join(cell(m, c) for c in columns) if m == "Hand motion" else f"{m} & " + " & ".join(cell(m, c) for c in columns) for m in ("Hand motion", "Skin temperature")])
SHORT = {"Frontal theta": r"Frontal $\theta$", "Parietal alpha": r"Parietal $\alpha$", "Occipital alpha": r"Occipital $\alpha$", "Theta/alpha ratio": r"$\theta/\alpha$ ratio", "Engagement index": "Engagement", "Fatigue index": "Fatigue"}
write_table("wristband_eeg", "l" + "r" * len(EEG), ["Measure & " + " & ".join(SHORT[n] for n in EEG) + r" \\"],
            [f"{m} & " + " & ".join(tex(eeg.loc[(m, n, "assembly number removed"), "median"], 2, eeg.loc[(m, n, "assembly number removed"), "p"]) for n in EEG) for m in USED])
GREEK = {"delta": r"$\delta$", "theta": r"$\theta$", "alpha": r"$\alpha$", "beta": r"$\beta$", "gamma": r"$\gamma$ (30.5--45 Hz)"}
write_table("wristband_eeg_bands", "ll" + "r" * len(USED), ["Band & Region & " + " & ".join(USED) + r" \\"],
            [(r"\addlinespace " if i == 0 and b != "delta" else "") + f"{GREEK[b] if i == 0 else ''} & {r.capitalize()} & " + " & ".join(tex(bands.loc[(m, b, r), "median"], 2, bands.loc[(m, b, r), "p"]) for m in USED)
             for b in GREEK for i, r in enumerate(("frontal", "parietal", "occipital"))])
write_table("wristband_modality", "lrrrrr", [r"Measure & None & Audio & Move\_A & Move\_B & $p$ \\"],
            [f"{m} & " + " & ".join(f"{tex(modality.loc[f'Trend: {m}', k])} ({modality.loc[f'Trend: {m}', f'n {k}']:.0f})" for k in MODALITIES) + f" & {modality.loc[f'Trend: {m}', 'p']:.2f}" for m in [*USED, "Hand motion"]])
rows, before = [], None
for r in sensitivity.to_dict("records"):
    rows.append((r"\addlinespace " if before not in (None, r["signal"]) else "") + (f"{r['signal']} & " if before != r["signal"] else "& ") + r["indicator"]
                + f" & {r['rest: n']:.0f}/{r['trend: n']:.0f} & {tex(r['rest: r'], 2, r['rest: p'])} & {r['trend: median |rho|']:.2f} & {tex(r['trend: r'], 2, r['trend: p'])} & {tex(r['second half: r'], 2, r['second half: p'])} & {tex(r['duration: r'], 2, r['duration: p'])} & {r['secondary task: p']:.2f} & {tex(r['motion: median'], 2, r['motion: p'])}")
    before = r["signal"]
write_table("signal_sensitivity", "llrrrrrrrr", [r"& & & Rest-- & \multicolumn{3}{c}{Time on task} & Assembly & Second. & Hand \\", r"\cmidrule(lr){5-7}",
                                                 r"& & & work & Size & Whole & 2nd half & duration & task & motion \\",
                                                 r"Signal & Indicator & $n$ & $r$ & $|\rho|$ & $r$ & $r$ & $r$ & $p$ & $\rho$ \\"], rows)
write_table("wristband_availability", "llrrrrrl", [r"& Secondary & Worn & \multicolumn{2}{c}{EDA} & \multicolumn{2}{c}{Pulse (\%)} & \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
                                                  r"& task & (min) & Rest & Process & Heart & RMSSD & Not available \\", r"& & & (s) & (\%) & rate & & \\"],
            [f"{LABEL[p]} & {MODNAME[MOD[p]]} & {S[p]['minutes_before_baseline']:.1f} & {S[p]['clean_baseline_s']['EDA level']} & {S[p]['clean_process_pct']['EDA level']:.0f} & {S[p]['clean_process_pct']['Heart rate']:.0f} & {S[p]['clean_process_pct']['RMSSD']:.1f} & "
             + ("; ".join(x for x in ("EDA" if S[p]["valid_assemblies"]["EDA level"] == 0 else "EDA at rest" if S[p]["clean_baseline_s"]["EDA level"] < W.MIN_BASELINE_S else "", "" if p in has_trend["Heart rate"] else "heart rate") if x) or "--") for p in IDS])
(OUT / "wristband_numbers.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

# 6. Figures -------------------------------------------------------------------------------------------------------------------------
# examples of the skin conductance over the whole recording
examples = {"13": "responses at rest and at work", "29": "almost no signal until the skin is warm", "14": "contact losses during the work", "12": "no contact with the skin"}
fig, axes = plt.subplots(4, 1, figsize=(6.3, 6.4), sharex=True)
for ax, (key, text) in zip(axes, examples.items()):
    p = next(q for q in IDS if q.startswith(key))
    (start, stop), assemblies, _ = W.segments(p)
    (t, x), (tt, temp) = W.read(p, "eda"), W.read(p, "temperature")
    y, good = W.clean_eda(t, x, np.interp(t, tt, temp))
    first, last = assemblies["start"].iloc[0], assemblies["end"].iloc[-1]
    m = (np.arange(len(t)) % 4 == 0) & (t < last + 60)
    clock = lambda u: (u - first) / 60  # noqa: E731
    ax.axvspan(clock(start), clock(stop), color=GREY, alpha=0.45, lw=0)
    ax.axvspan(0, clock(last), color=BLUE, alpha=0.07, lw=0)
    ax.plot(clock(t[m]), x[m], color="#c9c9c9", lw=0.6, rasterized=True)
    ax.plot(clock(t[m]), np.where(good, y, np.nan)[m], color=BLUE, lw=0.9)
    top = np.nanpercentile(x[(t > start) & (t < last)], 99.8)
    ax.set_ylim(-0.04 * max(top, 0.1), 1.25 * max(top, 0.1))
    ax.text(0.01, 0.95, f"{LABEL[p]}: {text}", transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
axes[0].text(clock(stop) + 0.6, axes[0].get_ylim()[1] * 0.62, "rest", fontsize=8, color=INK2)
axes[0].text(2, axes[0].get_ylim()[1] * 0.04, "assembly process", fontsize=8, color=INK2)
axes[-1].set(xlabel="Time from the start of the first assembly (min)", xlim=(-42, 83))
fig.supylabel("Skin conductance (µS)", fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "wristband_examples.pdf", dpi=200)
plt.close(fig)

# evolution over the process, 5-min bins
bins = np.arange(0, 80, 5)
panels = [("eda", "EDA level (% of own median)", lambda v: 100 * v / v.median()), ("temperature", "Skin temperature (°C, centred)", lambda v: v - v.median()),
          ("hr", "Heart rate (bpm, centred)", lambda v: v - v.median()), ("motion", "Hand motion (% of own median)", lambda v: 100 * v / v.median())]
fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.4), sharex=True)
for ax, (column, title, scale) in zip(axes.flat, panels):
    curves = []
    for p in IDS:
        q = WIN[p][WIN[p]["segment"] == "process"]
        if column == "hr" and p not in has_trend["Heart rate"] or column == "eda" and p not in has_trend["EDA level"]:
            continue
        v = q[column].where(q["hr_ok"]) if column == "hr" else q[column]
        g = scale(v).groupby(((q["start_s"] - q["start_s"].iloc[0]) // 300 * 5)).agg(["median", "count"])
        curves.append(g["median"].where(g["count"] >= 3).reindex(bins))
        ax.plot(bins + 2.5, curves[-1], color=GREY, lw=0.6, alpha=0.6)
    q = pd.DataFrame(curves).quantile([0.25, 0.5, 0.75])
    ax.fill_between(bins + 2.5, q.loc[0.25], q.loc[0.75], color=BLUE, alpha=0.18, lw=0)
    ax.plot(bins + 2.5, q.loc[0.5], color=BLUE, lw=2)
    ax.axhline(100 if "%" in title else 0, color=INK2, lw=0.8, ls=":")
    ax.set_title(f"{title}, n = {len(curves)}", fontsize=8.5, loc="left")
    ax.set_ylim(*{"eda": (0, 250), "temperature": (-3, 1.5), "hr": (-14, 14), "motion": (40, 160)}[column])
for ax in axes[1]:
    ax.set_xlabel("Time from the start of the first assembly (min)")
fig.tight_layout()
fig.savefig(FIG_DIR / "wristband_evolution.pdf")
plt.close(fig)

# trends: whole process, first half, second half
names = [*USED, "Hand motion", "Skin temperature"]
fig, ax = plt.subplots(figsize=(6.3, 4.3))
jitter = np.random.default_rng(0)
for i, n in enumerate(names):
    for j, (condition, label, col) in enumerate((("main", "Whole process", BLUE), ("first half", "First half", "#8c8c8c"), ("second half", "Second half", ORANGE))):
        v = values_of(lambda p: S[p]["trend"][condition].get(n))
        v, y = v[np.isfinite(v)], len(names) - 1 - i + 0.27 - 0.27 * j
        ax.scatter(v, y + jitter.uniform(-0.07, 0.07, len(v)), s=9, color=col, alpha=0.5, lw=0, label=label if i == 0 else None)
        ax.plot([np.median(v)] * 2, [y - 0.11, y + 0.11], color=col, lw=2.2, solid_capstyle="butt")
        ax.text(1.07, y, f"{(v < 0).sum()} ↓  {(v > 0).sum()} ↑", va="center", fontsize=7.5, color=INK2)
ax.axvline(0, color=INK2, lw=0.8, ls=":")
ax.set_yticks(range(len(names)), names[::-1])
ax.set(xlim=(-1.05, 1.38), xticks=[-1, -0.5, 0, 0.5, 1], xlabel="Spearman ρ with assembly number (dots: participants; bars: medians)")
ax.legend(loc="lower center", bbox_to_anchor=(0.43, 1.0), ncol=3, frameon=False, fontsize=8, markerscale=1.8, handletextpad=0.2)
fig.tight_layout()
fig.savefig(FIG_DIR / "wristband_trend_rho.pdf")
plt.close(fig)

# delay between hand motion and changes of the skin conductance
fig, ax = plt.subplots(figsize=(6.3, 2.7))
ax.axvspan(1, 4, color=GREY, alpha=0.35, lw=0)
ax.fill_between(lag, *np.quantile(L, [0.25, 0.75], axis=0), color=BLUE, alpha=0.18, lw=0)
ax.plot(lag, np.median(L, axis=0), color=BLUE, lw=2)
ax.axvline(0, color=INK2, lw=0.8, ls=":")
ax.text(2.5, ax.get_ylim()[1], "delay of a\nsweat response", ha="center", va="top", fontsize=8, color=INK)
ax.set(xlabel="Delay of the skin conductance after the hand motion (s)", ylabel="Spearman ρ", xlim=(-10, 10))
fig.tight_layout()
fig.savefig(FIG_DIR / "wristband_motion_lag.pdf")
plt.close(fig)

# sensitivity of the signals on a common scale
SIGNAL_COLOR = {"EEG": BLUE, "EDA": ORANGE, "PPG": GREEN}
fig, axes = plt.subplots(1, 4, figsize=(6.3, 3.6), sharey=True)
order = sensitivity[::-1].reset_index(drop=True)
position = order.index + order["signal"].map({"PPG": 0, "EDA": 0.4, "EEG": 0.8})
for ax, (aspect, title) in zip(axes, (("rest", "Rest vs\nprocess"), ("trend", "Trend, whole\nprocess"), ("second half", "Trend,\nsecond half"), ("duration", "Assembly\nduration"))):
    for y, r in zip(position, order.to_dict("records")):
        ax.plot([r[f"{aspect}: low"], r[f"{aspect}: high"]], [y, y], color=SIGNAL_COLOR[r["signal"]], lw=1.6, solid_capstyle="butt")
        ax.plot(r[f"{aspect}: r"], y, "o", color=SIGNAL_COLOR[r["signal"]], ms=5.5, mec="white", mew=0.8)
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set(xlim=(-1.08, 1.08), xticks=[-1, 0, 1])
    ax.set_title(title, fontsize=8.5)
axes[0].set_yticks(position, order["indicator"])
for s in ("EEG", "EDA", "PPG"):
    axes[3].annotate(s, (1.0, position[order["signal"] == s].mean()), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
fig.supxlabel("Rank-biserial correlation r (lines: 95% bootstrap interval)", fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "signal_sensitivity.pdf")
plt.close(fig)

# 7. One page per measure, all participants with the same axes, grouped by secondary task -----------------------------------------------
sequence = sorted(IDS, key=lambda p: (MODALITIES.index(MOD[p]), p))
for m in ["EDA level", "SCR rate", "Heart rate", "Hand motion"]:
    column = {"Hand motion": "motion"}.get(m, m)
    curve = {p: ASM[p][column] for p in IDS}
    curve = {p: v if v.isna().all() else v / v.median() * 100 if m in ("EDA level", "Hand motion") else v - v.mean() for p, v in curve.items()}
    pooled = pd.concat(curve.values()).replace([np.inf, -np.inf], np.nan).dropna()
    fig, axes = plt.subplots(7, 6, figsize=(11.7, 13), sharex=True, sharey=True)
    for ax, p in zip(axes.flat, sequence):
        ax.plot(ASM[p]["assembly"], curve[p], color=MOD_COLOR[MOD[p]], lw=1, marker="o", ms=2)
        ax.axhline(100 if m in ("EDA level", "Hand motion") else 0, color=INK2, lw=0.5, ls=":")
        ax.set_title(f"{LABEL[p]} · {MODNAME[MOD[p]].replace(chr(92), '')} · " + (f"ρ {trend(p, m):+.2f}" if np.isfinite(trend(p, m)) else "no trend"), fontsize=7)
    for ax in axes.flat[len(sequence):]:
        ax.axis("off")
    axes.flat[0].set_ylim(*np.percentile(pooled, [1, 99]))
    fig.suptitle(f"{m}: assembly values " + ("in % of the participant's median" if m in ("EDA level", "Hand motion") else f"minus the participant's mean ({W.UNITS[m]})") + ", grouped by secondary task", fontsize=10, y=0.995)
    fig.supxlabel("Assembly number", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / f"wristband_per_participant_{m.replace(' ', '_').lower()}.pdf")
    plt.close(fig)
print("written:", OUT, "and", FIG_DIR)
