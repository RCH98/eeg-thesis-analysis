"""Skin conductance (EDA), pulse (PPG) and hand motion of the Empatica EmbracePlus wristband, for the same segments as the EEG.

Reads   csv_aggregati/{tags_corretti,eda,temperature,bvp,systolic_peaks,accelerometer}.csv in the shared folder (in place, never
        modified), the EEG markers, and the assemblies saved by the EEG notebooks
Writes  */outputs/wristband_<ID>.csv          one row per assembly
        */outputs/wristband_windows_<ID>.csv  one row per 10-s window of the baseline and of the process
        */outputs/wristband_<ID>.json         data quality, baseline, level relative to rest, trends and checks
        */outputs/wristband_<ID>.png          control plot of the whole recording
Usage   python3 wristband.py [participant ...]     (no arguments = all participants, about 20 s)

Times are on the clock of the wristband (Unix time). EEG time = wristband time - wristband_minus_eeg_s (summary_<ID>.json).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import rankdata, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("EEG_DATA_ROOT") or (PROJECT / "data_root.txt").read_text(encoding="utf-8").strip())
PARTICIPANTS = json.loads(Path(__file__).resolve().with_name("participants.json").read_text())
WORKERS = 6

# Settings. The same values apply to every participant -------------------------------------------------------------------
MARKER_MATCH_S = 10               # as in the EEG notebooks
WINDOW_S = 10                     # windows for the pulse quality (Orphanidou et al., 2015) and for the hand motion

# Skin conductance, 4 Hz
EDA_HZ = 4
EDA_LOWPASS_HZ = 0.35             # Kleckner et al. (2018)
EDA_RANGE_US = (0.05, 60)         # below: no contact with the skin; above: saturation (Kleckner et al., 2018)
EDA_MAX_SLOPE = 10                # µS/s (Kleckner et al., 2018)
EDA_MAX_CHANGE = 0.20             # relative change within 2 s (Böttcher et al., 2022)
TEMPERATURE_RANGE_C = (25, 40)    # wristband worn (Böttcher et al., 2022)
EDA_MARGIN_S = 5                  # also excluded around every invalid sample (Kleckner et al., 2018)
SCR_MIN_US = 0.05                 # smallest skin conductance response, trough to peak (upper end of 0.01-0.05: Boucsein et al., 2012)
SCR_MAX_RISE_S = 5                # longer rises are changes of the level
MIN_RESPONSES = 3                 # for a mean response amplitude

# Pulse (blood volume pulse, BVP), 64 Hz
BVP_HZ = 64
PULSE_BAND_HZ = (0.67, 8)         # zero-phase Butterworth, order 2 (Elgendi et al., 2013); 0.67 Hz = 40 beats/min
PUBLISHED_BAND_HZ = (0.5, 8)      # band of Elgendi et al., used as a check: fewer windows of the process are accepted
PULSE_RATE = (30, 180)            # a window is accepted for the heart rate if the rate is plausible, ...
MAX_INTERVAL_S = 3                # ... no beat interval is longer than 3 s, ...
MAX_INTERVAL_RATIO = 2.2          # ... longest / shortest interval is below 2.2 ...
MIN_PULSE_R = 0.86                # ... and the pulses resemble their average (Orphanidou et al., 2015)
RMSSD_PULSE_R = 0.98              # stricter limit for RMSSD, chosen with wristband_known_truth.py

# Missing data
MIN_BASELINE_S = 60               # level relative to rest: clean data in the baseline (as for the EEG)
MIN_PROCESS_SHARE = 0.10          # signal used: share of the process with clean data (as for the EEG)
MIN_ASSEMBLY_S = 30               # assembly value: clean data in the assembly (RMSSD needs 30 s: Stuyck et al., 2022)
MIN_SHARE_OF_ASSEMBLIES = 0.5     # trend: valid values in at least half of the assemblies (as for the EEG)

SETTLING_MIN = 30                 # dry electrodes at the wrist need about 30 min to settle (Tronstad et al., 2022)
STILL_G = 0.05                    # hand at rest: 90% of the baseline windows are below this value
MEASURES = ["EDA level", "SCR rate", "SCR amplitude", "Heart rate", "RMSSD"]
UNITS = {"EDA level": "µS", "SCR rate": "1/min", "SCR amplitude": "µS", "Heart rate": "bpm", "RMSSD": "ms"}
EEG_INDICATORS = ["Frontal theta", "Parietal alpha", "Occipital alpha", "Theta/alpha ratio", "Engagement index", "Fatigue index"]


# Reading ------------------------------------------------------------------------------------------------------------------
def segments(pid):
    """Baseline and assemblies on the wristband clock, exactly as in the EEG notebooks.

    The role of every segment comes from the corrected tags. Its times come from the EEG marker of the same event, or from the
    tag when that marker is missing. The interval between the baseline and the first assembly (training) is not used.
    """
    cfg = PARTICIPANTS[pid]
    out = (PROJECT / cfg["notebook"]).parent / "outputs"
    assemblies = pd.read_csv(out / f"assemblies_{pid}.csv")
    clock = json.loads((out / f"summary_{pid}.json").read_text())["wristband_minus_eeg_s"]   # Unix time of EEG second 0
    with open(DATA_ROOT / cfg["eeg"] / "diadem_eeg.csv") as fh:
        eeg_start = float(dict(zip(fh.readline().strip().split(","), fh.readline().strip().split(",")))["timestamp"]) / 1e6
    markers = pd.concat([pd.read_csv(DATA_ROOT / d / "userMarker.csv") for d in [cfg["eeg"], *cfg["continuation"]]])
    marker_time = markers["timestamp"].to_numpy(float) / 1e6 - eeg_start
    is_end = markers["value1"].to_numpy() == 1
    tags = pd.read_csv(DATA_ROOT / cfg["tags"])
    tag_time = dict(zip(tags["event_type"].str.strip(), tags["timestamp_us"] / 1e6))
    baseline = []
    for event in ("baseline_start", "baseline_end"):
        x = tag_time[event] - clock
        same, other = marker_time[is_end == event.endswith("_end")], marker_time[is_end != event.endswith("_end")]
        near, wrong_key = same[np.abs(same - x).argmin()], other[np.abs(other - x).argmin()]
        if abs(wrong_key - x) < 1 and abs(near - x) > 5:                             # marker made with the wrong key
            near = wrong_key
        baseline.append((near if abs(near - x) <= MARKER_MATCH_S else x) + clock)
    # check: every assembly saved by the notebook lies on its corrected tags
    difference = [abs(r.start_s + clock - tag_time[f"assembly_{int(r.assembly)}_start"]) for r in assemblies.itertuples()]
    assert max(difference) <= MARKER_MATCH_S + 0.01, f"{pid}: assembly and tag differ by {max(difference):.1f} s"
    return tuple(baseline), assemblies.assign(start=assemblies["start_s"] + clock, end=assemblies["end_s"] + clock), clock


def read(pid, name):
    """Times (Unix, s) and values of one signal."""
    x = pd.read_csv(DATA_ROOT / Path(PARTICIPANTS[pid]["tags"]).parent / f"{name}.csv").to_numpy(float)
    if name == "systolic_peaks":
        return np.sort(x[:, 0]) / 1e9
    return x[:, 0] / 1e6, x[:, 1:].squeeze()


def pieces(t, hz):
    """Slices without gaps."""
    cut = np.flatnonzero(np.diff(t) > 1.5 / hz) + 1
    return [slice(a, b) for a, b in zip(np.r_[0, cut], np.r_[cut, len(t)])]


# Skin conductance ------------------------------------------------------------------------------------------------------------
def clean_eda(t, x, temperature, lowpass=EDA_LOWPASS_HZ, temperature_range=TEMPERATURE_RANGE_C):
    """Low-pass filtered signal and mask of the valid samples."""
    y, bad = np.empty(len(x)), np.zeros(len(x), bool)
    for s in pieces(t, EDA_HZ):
        y[s] = signal.sosfiltfilt(signal.butter(2, lowpass, fs=EDA_HZ, output="sos"), x[s])
        span = pd.Series(y[s]).rolling(2 * EDA_HZ + 1, center=True, min_periods=1)
        highest, lowest = span.max().to_numpy(), span.min().to_numpy()
        bad[s] |= (highest - lowest) > EDA_MAX_CHANGE * np.maximum(highest, 1e-9)
        bad[s] |= np.abs(np.gradient(y[s])) * EDA_HZ > EDA_MAX_SLOPE
        bad[[s.start, s.stop - 1]] = True
    bad |= (y < EDA_RANGE_US[0]) | (y > EDA_RANGE_US[1])
    bad |= (temperature < temperature_range[0]) | (temperature > temperature_range[1])
    margin = np.ones(2 * EDA_MARGIN_S * EDA_HZ + 1)
    return y, np.convolve(bad, margin, "same") < 0.5


def skin_responses(t, y, valid, minimum=SCR_MIN_US):
    """Trough-to-peak responses that are valid from the onset to the peak."""
    peaks, troughs = signal.argrelmax(y)[0], signal.argrelmin(y)[0]
    k = np.searchsorted(troughs, peaks) - 1
    peak, onset = peaks[k >= 0], troughs[k[k >= 0]]
    invalid = np.r_[0, np.cumsum(~valid)]
    r = pd.DataFrame({"onset": t[onset], "peak": t[peak], "amplitude": y[peak] - y[onset]})
    # the rise is counted in samples: the rounding of the timestamps would decide at random about rises of exactly 5 s
    return r[(r["amplitude"] >= minimum) & (peak - onset <= SCR_MAX_RISE_S * EDA_HZ) & (invalid[peak + 1] == invalid[onset])].reset_index(drop=True)


# Pulse -------------------------------------------------------------------------------------------------------------------------
def find_peaks_msptd(x, length=8 * BVP_HZ, longest=BVP_HZ):
    """Automatic multi-scale peak detection (Bishop and Ercole, 2018) in overlapping 8-s blocks.

    A sample is a peak if it is higher than its neighbours at every distance up to the scale that gives the most local maxima.
    """
    found = []
    for start in range(0, max(len(x) - length, 0) + 1, length // 2):
        y = signal.detrend(x[start:start + length])
        higher = np.zeros((longest, len(y)), bool)
        for k in range(1, longest + 1):
            higher[k - 1, k:-k] = (y[k:-k] > y[:-2 * k]) & (y[k:-k] > y[2 * k:])
        scale = higher.sum(1).argmax() + 1
        found.append(start + np.flatnonzero(higher[:scale].all(0)))
    peaks = []
    for i in np.unique(np.concatenate(found)):                                      # two peaks closer than 0.33 s: keep the higher one
        if peaks and i - peaks[-1] < 60 / PULSE_RATE[1] * BVP_HZ:
            peaks[-1] = i if x[i] > x[peaks[-1]] else peaks[-1]
        else:
            peaks.append(i)
    return np.array(peaks, int)


def beats(t, bvp, band=PULSE_BAND_HZ):
    """Filtered pulse (systolic peaks upwards), sample of every beat, and beat time refined with a parabola through three samples."""
    pulse, index, when = np.full(len(bvp), np.nan), [], []
    for s in pieces(t, BVP_HZ):
        if s.stop - s.start < WINDOW_S * BVP_HZ:
            continue
        # in the EmbracePlus export the systolic peaks are the minima of the BVP signal
        x = signal.sosfiltfilt(signal.butter(2, band, "band", fs=BVP_HZ, output="sos"), -bvp[s])
        p = find_peaks_msptd(x)
        p = p[(p > 0) & (p < len(x) - 1)]
        before, at, after = x[p - 1], x[p], x[p + 1]
        curvature = before - 2 * at + after
        shift = np.where(curvature < 0, 0.5 * (before - after) / np.where(curvature < 0, curvature, 1), 0)
        pulse[s] = x
        index.append(s.start + p)
        when.append(t[s.start] + (p + shift) / BVP_HZ)
    return pulse, np.concatenate(index), np.concatenate(when)


def pulse_window(pulse, index, when, start, stop):
    """Quality, heart rate and squared successive differences of the beats of one window."""
    k = slice(*np.searchsorted(when, [start, stop]))
    i, interval = index[k], np.diff(when[k])
    out = {"pulse_r": np.nan, "hr": np.nan, "plausible": False, "ssd": 0.0, "n_differences": 0}
    if len(i) < 4:
        return out
    half = int(np.median(np.diff(i)) // 2)
    shapes = np.array([pulse[j - half:j + half + 1] for j in i if j >= half and j + half < len(pulse)])
    shapes = shapes[np.isfinite(shapes).all(1)] if len(shapes) else shapes
    if len(shapes) < 4:
        return out
    template = shapes.mean(0)
    rate = 60 / np.median(interval)
    difference = np.diff(interval) * 1000
    out.update(pulse_r=np.mean([np.corrcoef(s, template)[0, 1] for s in shapes]), hr=rate,
               plausible=bool(PULSE_RATE[0] <= rate <= PULSE_RATE[1] and interval.max() <= MAX_INTERVAL_S and interval.max() / interval.min() < MAX_INTERVAL_RATIO),
               ssd=float((difference ** 2).sum()), n_differences=len(difference))
    return out


# Statistics (same definitions as in the EEG notebooks) --------------------------------------------------------------------------
def enough(*series):
    ok = np.all([np.isfinite(v) for v in series], axis=0)
    return ok if ok.mean() >= MIN_SHARE_OF_ASSEMBLIES else None


def spearman(x, y):
    ok = enough(x, y)
    return np.nan if ok is None or np.ptp(y[ok]) == 0 or np.ptp(x[ok]) == 0 else spearmanr(x[ok], y[ok])[0]


def partial_spearman(x, y, *others):
    """Rank correlation of x and y after removing the linear effect of the ranks of the other variables."""
    ok = enough(x, y, *others)
    if ok is None or np.ptp(y[ok]) == 0:
        return np.nan
    z = np.column_stack([np.ones(ok.sum())] + [rankdata(v[ok]) for v in others])
    residual = [r - z @ np.linalg.lstsq(z, r, rcond=None)[0] for r in (rankdata(x[ok]), rankdata(y[ok]))]
    return np.nan if min(map(np.std, residual)) < 1e-9 else np.corrcoef(*residual)[0, 1]


def finite(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 4)


# One participant -----------------------------------------------------------------------------------------------------------------
def run(pid):
    baseline, assemblies, clock = segments(pid)
    process = (assemblies["start"].iloc[0], assemblies["end"].iloc[-1])
    out_dir = (PROJECT / PARTICIPANTS[pid]["notebook"]).parent / "outputs"

    # Signals
    t_eda, eda = read(pid, "eda")
    t_temp, temp = read(pid, "temperature")
    t_bvp, bvp = read(pid, "bvp")
    t_acc, acc = read(pid, "accelerometer")
    device_beats = read(pid, "systolic_peaks")
    temperature = np.interp(t_eda, t_temp, temp)
    worn_from = t_eda[0]
    versions = {"main": clean_eda(t_eda, eda, temperature), "1 Hz filter": clean_eda(t_eda, eda, temperature, lowpass=1.0),
                "temperature 30-40": clean_eda(t_eda, eda, temperature, temperature_range=(30, 40))}
    level, valid = versions["main"]
    responses = {"main": skin_responses(t_eda, level, valid)}
    for minimum in (0.01, 0.03):
        responses[f"{minimum} µS"] = skin_responses(t_eda, level, valid, minimum)
    for name in ("1 Hz filter", "temperature 30-40"):
        responses[name] = skin_responses(t_eda, *versions[name])
    pulse, index, when = beats(t_bvp, bvp)
    published = beats(t_bvp, bvp, PUBLISHED_BAND_HZ)

    # 10-s windows of the baseline and of the whole process
    rows = []
    for segment, (a, b) in (("baseline", baseline), ("process", process)):
        for start in np.arange(a, b - WINDOW_S + 1e-6, WINDOW_S):
            stop = start + WINDOW_S
            inside = assemblies[(assemblies["start"] <= start) & (assemblies["end"] >= stop)]
            e = slice(*np.searchsorted(t_eda, [start, stop]))
            m = acc[slice(*np.searchsorted(t_acc, [start, stop]))]
            d = np.diff(device_beats[slice(*np.searchsorted(device_beats, [start, stop]))])
            q = pulse_window(*published, start, stop)
            onset = responses["main"]["onset"]
            rows.append({"segment": segment, "assembly": inside["assembly"].iloc[0] if len(inside) else np.nan, "start_s": start - clock,
                         "eda": np.median(level[e]) if e.stop > e.start and valid[e].all() else np.nan,
                         "scr": int(((onset >= start) & (onset < stop)).sum()),
                         "temperature": temperature[e].mean() if e.stop > e.start else np.nan,
                         "motion": np.sqrt(m.var(0).sum()) if len(m) > BVP_HZ * WINDOW_S / 2 else np.nan,
                         **pulse_window(pulse, index, when, start, stop),
                         "hr_device": 60 / np.median(d) if len(d) > 3 else np.nan,
                         "hr_published_band": q["hr"] if q["plausible"] and q["pulse_r"] >= MIN_PULSE_R else np.nan})
    windows = pd.DataFrame(rows)
    windows["hr_ok"] = windows["plausible"] & (windows["pulse_r"] >= MIN_PULSE_R)
    windows["rmssd_ok"] = windows["plausible"] & (windows["pulse_r"] >= RMSSD_PULSE_R)
    quiet_limit = windows.loc[windows["segment"] == "process", "motion"].median()

    # Values of one segment: clean data needed, then level, responses, heart rate and RMSSD
    def eda_values(a, b, minimum_s, name="main"):
        y, ok = versions.get(name, versions["main"])
        s = slice(*np.searchsorted(t_eda, [a, b]))
        seconds = ok[s].sum() / EDA_HZ
        r = responses[name]
        r = r[(r["onset"] >= a) & (r["onset"] < b)]
        use = seconds >= minimum_s
        return {"clean EDA (s)": seconds, "EDA level": np.median(y[s][ok[s]]) if use else np.nan, "EDA level, 10th percentile": np.quantile(y[s][ok[s]], 0.1) if use else np.nan,
                "SCR rate": len(r) / seconds * 60 if use else np.nan,
                "SCR amplitude": r["amplitude"].mean() if use and len(r) >= MIN_RESPONSES else np.nan}

    def pulse_values(w, minimum_s):
        h, r = w[w["hr_ok"]], w[w["rmssd_ok"]]
        root = lambda q: np.sqrt(q["ssd"].sum() / q["n_differences"].sum())  # noqa: E731
        return {"clean pulse (s)": len(h) * WINDOW_S, "clean pulse, strict (s)": len(r) * WINDOW_S,
                "Heart rate": h["hr"].median() if len(h) * WINDOW_S >= minimum_s else np.nan,
                "RMSSD": root(r) if len(r) * WINDOW_S >= minimum_s else np.nan,
                "RMSSD, heart rate rule": root(h) if len(h) * WINDOW_S >= minimum_s else np.nan,
                "Heart rate, device": w["hr_device"].median() if w["hr_device"].notna().sum() * WINDOW_S >= minimum_s else np.nan}

    def window_values(w, minimum_s):
        """Values from a selection of windows only (used for the motion checks)."""
        e, h = w[w["eda"].notna()], w[w["hr_ok"]]
        return {"EDA level": e["eda"].median() if len(e) * WINDOW_S >= minimum_s else np.nan,
                "SCR rate": e["scr"].sum() / len(e) * 60 / WINDOW_S if len(e) * WINDOW_S >= minimum_s else np.nan,
                "Heart rate": h["hr"].median() if len(h) * WINDOW_S >= minimum_s else np.nan}

    in_process = windows[windows["segment"] == "process"]
    rest = {**eda_values(*baseline, MIN_BASELINE_S), **pulse_values(windows[windows["segment"] == "baseline"], MIN_BASELINE_S)}
    work = {**eda_values(*process, MIN_BASELINE_S), **pulse_values(in_process, MIN_BASELINE_S)}
    process_s = process[1] - process[0]
    share = {"EDA level": work["clean EDA (s)"] / process_s, "Heart rate": work["clean pulse (s)"] / process_s, "RMSSD": work["clean pulse, strict (s)"] / process_s}
    share["SCR rate"] = share["SCR amplitude"] = share["EDA level"]

    rows, checks = [], {c: [] for c in ("temperature 30-40", "1 Hz filter", "10th percentile", "0.01 µS", "0.03 µS", "quiet half", "stricter pulse rule", "pulse band 0.5-8 Hz", "device beats")}
    for a in assemblies.itertuples():
        w = windows[windows["assembly"] == a.assembly]
        values = {**eda_values(a.start, a.end, MIN_ASSEMBLY_S), **pulse_values(w, MIN_ASSEMBLY_S)}
        rows.append({"assembly": int(a.assembly), "participant": pid, "start_s": a.start_s, "end_s": a.end_s, "duration_s": a.duration_s,
                     "minutes since start": (a.start - worn_from) / 60, "motion": w["motion"].mean(), "temperature": w["temperature"].mean(), **values})
        for c in ("temperature 30-40", "1 Hz filter", "0.01 µS", "0.03 µS"):
            checks[c].append(eda_values(a.start, a.end, MIN_ASSEMBLY_S, c))
        checks["10th percentile"].append({"EDA level": values["EDA level, 10th percentile"]})
        checks["quiet half"].append(window_values(w[w["motion"] <= quiet_limit], MIN_ASSEMBLY_S))
        strict = w[w["hr_ok"] & (w["pulse_r"] >= 0.93)]
        checks["stricter pulse rule"].append({"Heart rate": strict["hr"].median() if len(strict) * WINDOW_S >= MIN_ASSEMBLY_S else np.nan})
        band = w["hr_published_band"].dropna()
        checks["pulse band 0.5-8 Hz"].append({"Heart rate": band.median() if len(band) * WINDOW_S >= MIN_ASSEMBLY_S else np.nan})
        checks["device beats"].append({"Heart rate": values["Heart rate, device"]})
    table = pd.DataFrame(rows)
    for m in MEASURES:                                                              # signal without 10% of the process: not used
        if m != "RMSSD" and share[m] < MIN_PROCESS_SHARE:
            table[m] = np.nan
            work[m] = np.nan
            for c in checks.values():
                for r in c:
                    r[m] = np.nan
    change = lambda x, b, m: x - b if m == "SCR rate" else (x - b) / b * 100  # noqa: E731
    for m in MEASURES:
        table[f"{m} vs rest"] = change(table[m], rest[m], m)

    # Trends over the assemblies, checks, relation with duration, motion and EEG
    number, duration, motion = (table[c].to_numpy(float) for c in ("assembly", "duration_s", "motion"))
    values = {m: table[m].to_numpy(float) for m in MEASURES}
    late = table["minutes since start"].to_numpy() >= SETTLING_MIN
    trend = {"main": {m: spearman(number, v) for m, v in values.items()}}
    for c, r in checks.items():
        alternative = pd.DataFrame(r)
        trend[c] = {m: spearman(number, alternative[m].to_numpy(float)) for m in MEASURES if m in alternative}
    trend["after 30 min"] = {m: spearman(number[late], v[late]) if late.sum() >= 5 else np.nan for m, v in values.items()}
    second = np.arange(len(table)) >= len(table) // 2
    context = {"Hand motion": motion, "Skin temperature": table["temperature"].to_numpy(float)}
    trend["main"].update({m: spearman(number, v) for m, v in context.items()})
    for half, k in (("first half", ~second), ("second half", second)):
        trend[half] = {m: spearman(number[k], v[k]) for m, v in {**values, **context}.items()}
    trend["motion removed"] = {m: partial_spearman(number, v, motion) for m, v in values.items()}
    trend["second half, motion removed"] = {m: partial_spearman(number[second], v[second], motion[second]) for m, v in values.items()}
    trend["temperature removed"] = {m: partial_spearman(number, v, table["temperature"].to_numpy(float)) for m, v in values.items()}
    eeg = pd.read_csv(out_dir / f"assemblies_{pid}.csv")
    still = in_process[in_process["motion"] < STILL_G]

    # Is the change of skin conductance simultaneous with the hand motion (mechanical) or delayed by 1-4 s (sweat gland response)?
    energy = np.convolve((signal.sosfiltfilt(signal.butter(2, 0.5, "high", fs=BVP_HZ, output="sos"), acc, axis=0) ** 2).sum(1), np.ones(32) / 32, "same")
    y1, ok1 = versions["1 Hz filter"]
    movement = np.interp(t_eda, t_acc, energy)
    speed = np.abs(np.gradient(np.log(np.maximum(y1, 0.01)))) * EDA_HZ
    use = np.flatnonzero((t_eda >= process[0] + 10) & (t_eda < process[1] - 10) & ok1)
    lags = np.arange(-10 * EDA_HZ, 10 * EDA_HZ + 1)
    lag_rho = [spearmanr(movement[use], speed[use + k])[0] for k in lags] if len(use) >= MIN_PROCESS_SHARE * process_s * EDA_HZ else None

    # Relation with motion between the windows of the same assembly
    w = in_process[in_process["assembly"].notna()]
    centred = lambda v: v - v.groupby(w.loc[v.index, "assembly"]).transform("mean")  # noqa: E731
    coupling = {}
    for m, v in (("EDA level", w["eda"]), ("SCR rate", w["scr"].where(w["eda"].notna()).astype(float)), ("Heart rate", w["hr"].where(w["hr_ok"])),
                 ("RMSSD, heart rate rule", np.sqrt(w["ssd"] / w["n_differences"].where(w["n_differences"] > 0)).where(w["hr_ok"]))):
        v = v.dropna()
        coupling[m] = spearmanr(centred(w.loc[v.index, "motion"]), centred(v), nan_policy="omit")[0] if len(v) >= 30 and v.std() > 0 else np.nan

    gap = lambda t, hz, a, b: round(float(sum(max(min(t[i + 1], b) - max(t[i], a), 0) for i in np.flatnonzero(np.diff(t) > 1.5 / hz))), 1)  # noqa: E731
    summary = {
        "participant": pid, "n_assemblies": len(table), "process_min": round(process_s / 60, 1),
        "minutes_before_baseline": round((baseline[0] - worn_from) / 60, 1), "minutes_before_process": round((process[0] - worn_from) / 60, 1),
        "assemblies_after_30_min": int(late.sum()),
        "missing_s": {k: {"baseline": gap(t, hz, *baseline), "process": gap(t, hz, *process)} for k, t, hz in (("eda", t_eda, EDA_HZ), ("bvp", t_bvp, BVP_HZ), ("accelerometer", t_acc, BVP_HZ))},
        "clean_baseline_s": {"EDA level": round(rest["clean EDA (s)"]), "Heart rate": rest["clean pulse (s)"], "RMSSD": rest["clean pulse, strict (s)"]},
        "clean_process_pct": {m: round(100 * share[m], 1) for m in ("EDA level", "Heart rate", "RMSSD")},
        "accepted_published_band_pct": {k: round(100 * float(g["hr_published_band"].notna().mean()), 1) for k, g in windows.groupby("segment")},
        "below_contact_pct": {"baseline": round(100 * float((level[slice(*np.searchsorted(t_eda, baseline))] < EDA_RANGE_US[0]).mean()), 1),
                              "process": round(100 * float((level[slice(*np.searchsorted(t_eda, process))] < EDA_RANGE_US[0]).mean()), 1)},
        "temperature": {"baseline": finite(temperature[slice(*np.searchsorted(t_eda, baseline))].mean()), "process": finite(temperature[slice(*np.searchsorted(t_eda, process))].mean())},
        "motion": {"baseline": finite(windows.loc[windows["segment"] == "baseline", "motion"].median()), "process": finite(in_process["motion"].median()),
                   "still_pct": round(100 * float((in_process["motion"] < STILL_G).mean()), 1)},
        "motion_duration": finite(spearman(duration, motion)),
        "rest": {k: finite(v) for k, v in rest.items()}, "process": {k: finite(v) for k, v in work.items()},
        "level": {m: finite(change(work[m], rest[m], m)) for m in MEASURES},
        "level_still_hand": {m: finite(change(v, rest[m], m)) for m, v in window_values(still, MIN_ASSEMBLY_S).items()},
        "level_after_30_min": {m: finite(change(np.nanmedian(values[m][late]) if late.any() and np.isfinite(values[m][late]).any() else np.nan, rest[m], m)) for m in ("EDA level", "SCR rate", "Heart rate")},
        "hr_difference_device": finite((windows["hr"] - windows["hr_device"])[windows["hr_ok"]].median()),
        "hr_agreement_5bpm_pct": {s: finite(100 * ((g["hr"] - g["hr_device"]).abs() <= 5).mean()) for s, g in windows[windows["hr_ok"]].groupby("segment")},
        "valid_assemblies": {m: int(np.isfinite(v).sum()) for m, v in values.items()},
        "trend": {c: {m: finite(v) for m, v in r.items()} for c, r in trend.items()},
        "duration": {m: {"raw": finite(spearman(duration, v)), "assembly number removed": finite(partial_spearman(duration, v, number)),
                         "assembly number and motion removed": finite(partial_spearman(duration, v, number, motion))} for m, v in values.items()},
        "eeg": {m: {n: {"raw": finite(spearman(eeg[n].to_numpy(float), v)), "assembly number removed": finite(partial_spearman(eeg[n].to_numpy(float), v, number))}
                    for n in EEG_INDICATORS} for m, v in values.items()},
        "motion_coupling": {m: finite(v) for m, v in coupling.items()},
        "motion_lag_rho": None if lag_rho is None else [finite(v) for v in lag_rho],
    }
    table.round(5).to_csv(out_dir / f"wristband_{pid}.csv", index=False)
    windows.round(5).to_csv(out_dir / f"wristband_windows_{pid}.csv", index=False)
    (out_dir / f"wristband_{pid}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    control_plot(out_dir / f"wristband_{pid}.png", pid, clock, baseline, assemblies, t_eda, eda, level, valid, responses["main"], temperature, windows, summary)
    return summary


def control_plot(path, pid, clock, baseline, assemblies, t, raw, level, valid, responses, temperature, windows, s):
    minutes = lambda x: (np.asarray(x) - clock) / 60  # noqa: E731
    fig, ax = plt.subplots(4, 1, figsize=(13, 8.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1, 1.6, 1]})
    for a in ax:
        a.axvspan(*minutes(baseline), color="#2e9e6a", alpha=0.18, lw=0)
        for q in assemblies.itertuples():
            a.axvspan(*minutes([q.start, q.end]), color="#257de0", alpha=0.07 if q.assembly % 2 else 0.13, lw=0)
    ax[0].plot(minutes(t), raw, color="#c8c8c8", lw=0.6, label="recorded")
    ax[0].plot(minutes(t), np.where(valid, level, np.nan), color="#257de0", lw=0.9, label="filtered, valid")
    ax[0].plot(minutes(responses["peak"]), np.interp(responses["peak"], t, level), ".", color="#f47230", ms=2.5, label="responses")
    top = np.nanpercentile(raw[(t >= baseline[0]) & (t <= assemblies["end"].iloc[-1])], 99.8)
    ax[0].set(ylabel="Skin conductance (µS)", ylim=(-0.05 * top, max(1.08 * top, 0.06)))
    ax[0].legend(loc="upper left", ncol=3, fontsize=8, frameon=False)
    ax[1].plot(minutes(t), temperature, color="#191919", lw=0.8)
    ax[1].set(ylabel="Skin temp. (°C)")
    windows = pd.concat([windows[windows["segment"] == "baseline"], pd.DataFrame([{"hr_ok": False, "rmssd_ok": False}]), windows[windows["segment"] == "process"]], ignore_index=True)
    windows[["hr_ok", "rmssd_ok"]] = windows[["hr_ok", "rmssd_ok"]].astype(bool)
    x = windows["start_s"] / 60
    ax[2].plot(x, windows["hr_device"], color="#c8c8c8", lw=0.7, label="device beats, all windows")
    ax[2].plot(x[windows["hr_ok"]], windows.loc[windows["hr_ok"], "hr"], ".", color="#257de0", ms=3, label="accepted windows")
    ax[2].plot(x[windows["rmssd_ok"]], windows.loc[windows["rmssd_ok"], "hr"], ".", color="#f47230", ms=4, label="accepted for RMSSD")
    ax[2].set(ylabel="Heart rate (bpm)", ylim=np.nanpercentile(windows["hr_device"], [0.5, 99.5]) + [-8, 12])
    ax[2].legend(loc="upper left", ncol=3, fontsize=8, frameon=False)
    ax[3].plot(x, windows["motion"], color="#191919", lw=0.7)
    ax[3].set(ylabel="Hand motion (g)", xlabel="Time on the EEG axis (min). Green: resting baseline. Blue: assemblies")
    start = min(minutes(baseline[0]), minutes(t[0]))
    ax[3].set_xlim(max(start, minutes(baseline[0]) - 20), minutes(assemblies["end"].iloc[-1]) + 1)
    r = s["trend"]["main"]
    fig.suptitle(f"P{pid[:2]}: trend over the assemblies (ρ): " + ", ".join(f"{m} {'--' if r[m] is None else format(r[m], '+.2f')}" for m in MEASURES), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def make_local(files):
    """OneDrive keeps files online-only; parallel downloads can be cancelled, so read missing files one at a time."""
    for f in files:
        for _ in range(3):
            if not f.stat().st_size or f.stat().st_blocks:
                break
            try:
                f.read_bytes()
            except OSError:
                time.sleep(5)
        else:
            print("download failed:", f)


if __name__ == "__main__":
    chosen = [p for p in PARTICIPANTS if len(sys.argv) == 1 or any(a in p for a in sys.argv[1:])]
    for p in chosen:
        folder = DATA_ROOT / Path(PARTICIPANTS[p]["tags"]).parent
        make_local([folder / f"{n}.csv" for n in ("tags_corretti", "eda", "temperature", "bvp", "systolic_peaks", "accelerometer")])
    with ProcessPoolExecutor(WORKERS) as pool:
        for s in pool.map(run, chosen):
            print(s["participant"][:2], "valid assemblies", s["valid_assemblies"], "of", s["n_assemblies"], flush=True)
