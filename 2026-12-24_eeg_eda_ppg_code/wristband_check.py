"""Independent check of wristband.py and wristband_group.py: a second implementation that shares no code with them.

It starts from the raw files of the device (.avro) instead of the exported CSV files, rebuilds the segments from the raw EEG
markers and tags, and computes every value again with other methods:
    filter              multiplication by the squared Butterworth response in the frequency domain (instead of a forward-backward filter)
    artifacts           moving extremes and dilation of the mask (instead of rolling windows and a convolution)
    skin responses      walk along the signal from every trough to the next peak
    beats               two moving averages (Elgendi et al., 2013) instead of the multi-scale detector, steepest upstroke for RMSSD
    statistics          ranks and formulas written out: Spearman, recursive partial correlation, exact Wilcoxon test, Kruskal-Wallis
Values with the same definition must agree to rounding. Heart rate and RMSSD use another detector, so they must agree closely.

Writes  group_results/wristband_check.txt
Usage   python3 wristband_check.py     (about 1 minute)
"""
import io
import json
import struct
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.stats import chi2

A = Path(__file__).resolve().parents[1]
ROOT = Path((A / "data_root.txt").read_text(encoding="utf-8").strip())
P = json.loads(Path(__file__).resolve().with_name("participants.json").read_text())
INDICATORS = ["Frontal theta", "Parietal alpha", "Occipital alpha", "Theta/alpha ratio", "Engagement index", "Fatigue index"]
EXACT = ["EDA level", "SCR rate", "SCR amplitude"]


# Raw files: Avro object container (specification 1.11) ------------------------------------------------------------------------------
class Avro:
    def __init__(self, data):
        self.b, self.p, self.names = io.BytesIO(data), 0, {}
        assert self.b.read(4) == b"Obj\x01"
        meta = self.value({"type": "map", "values": "bytes"})
        sync = self.b.read(16)
        schema = json.loads(meta["avro.schema"])
        self.register(schema)
        self.records = []
        while self.b.tell() < len(data):
            count, size = self.integer(), self.integer()
            block = self.b.read(size)
            assert self.b.read(16) == sync
            outer, self.b = self.b, io.BytesIO(zlib.decompress(block, -15) if meta.get("avro.codec") == b"deflate" else block)
            self.records += [self.value(schema) for _ in range(count)]
            self.b = outer

    def integer(self):
        shift = total = 0
        while True:
            c = self.b.read(1)[0]
            total |= (c & 127) << shift
            if c < 128:
                return (total >> 1) ^ -(total & 1)
            shift += 7

    def integers(self, n):
        """n consecutive variable-length integers, decoded together."""
        start = self.b.tell()
        raw = np.frombuffer(self.b.read(10 * n), np.uint8)
        last = np.flatnonzero(raw < 128)[:n]
        first = np.r_[0, last[:-1] + 1]
        total = np.zeros(n, np.int64)
        for k in range(int((last - first).max()) + 1):
            inside = first + k <= last
            total[inside] |= (raw[first[inside] + k].astype(np.int64) & 127) << (7 * k)
        self.b.seek(start + int(last[-1]) + 1)
        return (total >> 1) ^ -(total & 1)

    def register(self, s):
        if isinstance(s, list):
            for x in s:
                self.register(x)
        elif isinstance(s, dict):
            if "name" in s and s["type"] in ("record", "enum", "fixed"):
                self.names[s["name"]] = s
            for x in [f["type"] for f in s.get("fields", [])] + [s[k] for k in ("items", "values") if k in s]:
                self.register(x)

    def value(self, s):
        if isinstance(s, list):
            return self.value(s[self.integer()])
        kind = s["type"] if isinstance(s, dict) else s
        if isinstance(kind, (dict, list)):
            return self.value(kind)
        if kind == "null":
            return None
        if kind == "boolean":
            return self.b.read(1) != b"\0"
        if kind in ("int", "long"):
            return self.integer()
        if kind in ("float", "double"):
            return struct.unpack("<" + kind[0], self.b.read(4 if kind == "float" else 8))[0]
        if kind in ("string", "bytes"):
            v = self.b.read(self.integer())
            return v.decode() if kind == "string" else v
        if kind == "record":
            return {f["name"]: self.value(f["type"]) for f in s["fields"]}
        if kind == "enum":
            return s["symbols"][self.integer()]
        if kind in ("array", "map"):
            out = {} if kind == "map" else []
            while True:
                n = self.integer()
                if n == 0:
                    return out if kind == "map" or not out or not isinstance(out[0], np.ndarray) else np.concatenate(out)
                if n < 0:
                    self.integer()
                    n = -n
                if kind == "map":
                    for _ in range(n):
                        key = self.value("string")
                        out[key] = self.value(s["values"])
                elif s["items"] in ("float", "double"):
                    size = 4 if s["items"] == "float" else 8
                    out.append(np.frombuffer(self.b.read(size * n), f"<f{size}").astype(float))
                elif s["items"] in ("int", "long"):
                    out.append(self.integers(n))
                else:
                    out += [self.value(s["items"]) for _ in range(n)]
        return self.value(self.names[kind.split(".")[-1]])


def recording(pid):
    """Continuous pieces [(sample times, samples)] of every signal, and the version of the device algorithm.

    The sampling rate stored in every file is the measured one (for example 64.02 Hz), so each file has its own time axis.
    """
    folder = next((ROOT / "Database Empatica EDA PPG").glob(f"P{int(pid[:2])}-*"))
    files = [Avro(f.read_bytes()).records[0] for f in sorted(folder.glob("*.avro"))]
    out, version = {}, {f["algoVersion"]["major"] if isinstance(f["algoVersion"], dict) else str(f["algoVersion"]) for f in files}
    for name, nominal in (("eda", 4), ("temperature", 1), ("bvp", 64), ("accelerometer", 64)):
        parts = []
        for d in sorted((f["rawData"][name] for f in files), key=lambda q: q["timestampStart"]):
            if name == "accelerometer":
                i = d["imuParams"]
                scale = i["conversionFactor"] or (i["physicalMax"] - i["physicalMin"]) / (i["digitalMax"] - i["digitalMin"])
                v = np.stack([np.asarray(d[k], float) for k in "xyz"], 1) * scale if len(d["x"]) else np.empty((0, 3))
            else:
                v = np.asarray(d["values"], float)
            if not len(v):
                continue
            t = d["timestampStart"] / 1e6 + np.arange(len(v)) / d["samplingFrequency"]
            if parts and t[0] - parts[-1][0][-1] <= 1.5 / nominal:
                parts[-1] = (np.concatenate([parts[-1][0], t]), np.concatenate([parts[-1][1], v]))
            else:
                parts.append((t, v))
        out[name] = parts
    return out, version


def segments(pid):
    """Start and end of the baseline and of every assembly, from the raw EEG markers and the corrected tags."""
    c = P[pid]
    with open(ROOT / c["eeg"] / "diadem_eeg.csv") as f:
        header, row = f.readline().strip().split(","), f.readline().strip().split(",")
    zero = float(row[header.index("timestamp")])
    m = pd.concat([pd.read_csv(ROOT / d / "userMarker.csv") for d in [c["eeg"], *c["continuation"]]])
    marker, end = (m["timestamp"].to_numpy(float) - zero) / 1e6, m["value1"].to_numpy() == 1
    tags = pd.read_csv(ROOT / c["tags"])
    tag = (tags["timestamp_us"].to_numpy(float) - zero) / 1e6
    offsets = (tag[:, None] - marker).ravel()
    best = max(offsets, key=lambda o: (np.abs(tag[:, None] - o - marker).min(1) < 2).sum())
    d = tag[:, None] - best - marker
    d = d[np.arange(len(d)), np.abs(d).argmin(1)]
    offset = best + np.median(d[np.abs(d) < 2])
    times = {}
    for event, x in zip(tags["event_type"].str.strip(), tag - offset):
        same, other = marker[end == event.endswith("_end")], marker[end != event.endswith("_end")]
        s, o = same[np.abs(same - x).argmin()], other[np.abs(other - x).argmin()]
        times[event] = (o if abs(o - x) < 1 and abs(s - x) > 5 else s if abs(s - x) <= 10 else x)
    clock = offset + zero / 1e6
    length = {e: times[e.replace("start", "end")] - times[e] for e in times if e.endswith("start")}
    # the EEG outputs keep the start and end of the assemblies with 0.01 s (the duration is exact); without the same rounding, a sample at the edge can move
    times = {e: (round(v, 2) if e.startswith("assembly") else v) + clock for e, v in times.items()}
    n = sum(e.startswith("assembly") and e.endswith("start") for e in times)
    order = sorted((e for e in times if e.startswith("assembly") and e.endswith("start")), key=lambda e: int(e.split("_")[1]))
    assert len(order) == n
    return (times["baseline_start"], times["baseline_end"]), [(int(e.split("_")[1]), times[e], times[e.replace("start", "end")], length[e]) for e in order]


# Signals ----------------------------------------------------------------------------------------------------------------------------
def zero_phase(x, rate, low=None, high=None):
    """Second-order Butterworth filter applied forwards and backwards = multiplication by its squared magnitude."""
    pad = min(len(x) - 1, int(30 * rate))
    y = np.concatenate([2 * x[0] - x[pad:0:-1], x, 2 * x[-1] - x[-2:-pad - 2:-1]])
    w = np.tan(np.pi * np.fft.rfftfreq(len(y), 1 / rate) / rate)
    if low is None:
        gain = 1 / (1 + (w / np.tan(np.pi * high / rate)) ** 4)
    else:
        a, b = np.tan(np.pi * low / rate), np.tan(np.pi * high / rate)
        with np.errstate(divide="ignore", over="ignore"):
            gain = 1 / (1 + ((w * w - a * b) / (w * (b - a))) ** 4)
        gain[0] = 0
    return np.fft.irfft(np.fft.rfft(y) * gain, len(y))[pad:pad + len(x)]


def skin(eda, temperature):
    """Time, filtered signal and validity of every sample; onset, peak and amplitude of every response."""
    rate = 4
    temp_time, temp_value = (np.concatenate(q) for q in zip(*temperature))
    T, Y, OK, R = [], [], [], []
    for t, x in eda:
        y = zero_phase(x, rate, high=0.35)
        degrees = np.interp(t, temp_time, temp_value)
        top, bottom = maximum_filter1d(y, 9, mode="nearest"), minimum_filter1d(y, 9, mode="nearest")
        slope = np.empty(len(y))
        slope[1:-1], slope[0], slope[-1] = (y[2:] - y[:-2]) * rate / 2, (y[1] - y[0]) * rate, (y[-1] - y[-2]) * rate
        bad = (y < 0.05) | (y > 60) | (np.abs(slope) > 10) | (top - bottom > 0.2 * np.maximum(top, 1e-9)) | (degrees < 25) | (degrees > 40)
        bad[[0, -1]] = True
        good = ~binary_dilation(bad, iterations=20)
        trough = None
        for i in range(1, len(y) - 1):
            if y[i] < y[i - 1] and y[i] < y[i + 1]:
                trough = i
            elif y[i] > y[i - 1] and y[i] > y[i + 1] and trough is not None:
                if y[i] - y[trough] >= 0.05 and i - trough <= 20 and good[trough:i + 1].all():
                    R.append((t[trough], y[i] - y[trough]))
        T.append(t), Y.append(y), OK.append(good)
    return np.concatenate(T), np.concatenate(Y), np.concatenate(OK), np.array(R).reshape(-1, 2), (temp_time, temp_value)


def pulse(bvp):
    """Beats of every continuous piece: systolic peak (whole samples) and steepest upstroke (parabola)."""
    rate, out = 64, []
    for t, x in bvp:
        if len(x) < 10 * rate:
            continue
        y = zero_phase(-x, rate, 0.67, 8)                                            # systolic peaks are minima in the raw signal
        z = np.clip(y, 0, None) ** 2
        block = uniform_filter1d(z, 7) > uniform_filter1d(z, 43) + 0.02 * uniform_filter1d(z, int(10 * rate))        # 111 and 667 ms
        edge = np.flatnonzero(np.diff(np.r_[False, block, False].astype(int)))
        peaks = [a + int(y[a:b].argmax()) for a, b in zip(edge[::2], edge[1::2]) if b - a >= 7]
        kept = []
        for p in peaks:
            if kept and p - kept[-1] < 0.33 * rate:
                kept[-1] = p if y[p] > y[kept[-1]] else kept[-1]
            else:
                kept.append(p)
        kept, dy = np.array(kept), np.gradient(y)
        upstroke = np.full(len(kept), np.nan)
        for j, p in enumerate(kept):
            if p > 20:
                k = p - 20 + int(dy[p - 20:p].argmax())
                if 0 < k < len(y) - 1:
                    a, b, c = dy[k - 1:k + 2]
                    upstroke[j] = k + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0)
        out.append((t[0], t[-1], y, kept, t[kept], np.interp(upstroke, np.arange(len(t)), t)))
    return out


def pulse_window(parts, a, b):
    """(accepted for the heart rate, pulse quality, rate, sum of squared differences, number of differences)"""
    for start, stop, y, index, when, upstroke in parts:
        if start <= a + 0.02 and stop >= b - 0.02:
            k = (when >= a) & (when < b)
            p, gap = index[k], np.diff(when[k])
            if len(p) < 4:
                return False, np.nan, np.nan, 0, 0
            half = int(np.median(np.diff(p)) // 2)
            q = p[(p >= half) & (p + half < len(y))]
            if len(q) < 4:
                return False, np.nan, np.nan, 0, 0
            shape = y[q[:, None] + np.arange(-half, half + 1)]
            shape = shape - shape.mean(1, keepdims=True)
            mean = shape.mean(0)
            r = float(np.mean(shape @ mean / np.sqrt((shape ** 2).sum(1) * (mean ** 2).sum())))
            hr = 60 / np.median(gap)
            d = np.diff(np.diff(upstroke[k])) * 1000
            fine = 30 <= hr <= 180 and gap.max() <= 3 and gap.max() / gap.min() < 2.2
            return bool(fine and r >= 0.86), r if fine else np.nan, hr, float((d ** 2).sum()), len(d)
    return False, np.nan, np.nan, 0, 0


def participant(pid):
    signals, version = recording(pid)
    rest, assemblies = segments(pid)
    t, y, ok, responses, (tt, temp) = skin(signals["eda"], signals["temperature"])
    beats, acc = pulse(signals["bvp"]), signals["accelerometer"]

    def eda(a, b, need):
        inside = (t >= a) & (t < b)
        seconds = (inside & ok).sum() / 4
        r = responses[(responses[:, 0] >= a) & (responses[:, 0] < b)]
        if seconds < need:
            return seconds, np.nan, np.nan, np.nan
        return seconds, np.median(y[inside & ok]), 60 * len(r) / seconds, r[:, 1].mean() if len(r) >= 3 else np.nan

    def motion(a, b):
        q = np.concatenate([v[np.searchsorted(u, a):np.searchsorted(u, b)] for u, v in acc])
        return np.sqrt(sum(np.mean(q[:, k] ** 2) - np.mean(q[:, k]) ** 2 for k in range(3))) if len(q) > 320 else np.nan

    begin, stop = assemblies[0][1], assemblies[-1][2]
    window = lambda a: (a, *pulse_window(beats, a, a + 10), motion(a, a + 10))  # noqa: E731
    at_rest = [window(a) for a in np.arange(rest[0], rest[1] - 10 + 1e-6, 10)]
    at_work = [window(a) for a in np.arange(begin, stop - 10 + 1e-6, 10)]

    def heart(windows, need):
        hr = [w[3] for w in windows if w[1]]
        return np.median(hr) if 10 * len(hr) >= need else np.nan

    def rmssd(windows, limit, need):
        q = [(w[4], w[5]) for w in windows if w[2] >= limit]
        return np.sqrt(sum(a for a, _ in q) / sum(b for _, b in q)) if 10 * len(q) >= need else np.nan

    rows = []
    for n, a, b, duration in assemblies:
        inside = [w for w in at_work if w[0] >= a and w[0] + 10 <= b]
        e = eda(a, b, 30)
        rows.append({"participant": pid, "assembly": n, "start": a, "duration": duration, "clean EDA (s)": e[0], "EDA level": e[1], "SCR rate": e[2], "SCR amplitude": e[3], "Heart rate": heart(inside, 30),
                     "motion": np.nanmean([w[6] for w in inside]), "temperature": np.mean([np.interp(np.arange(np.ceil(w[0] * 4) / 4, w[0] + 10, 0.25), tt, temp).mean() for w in inside])})
    table = pd.DataFrame(rows)
    e0, e1 = eda(*rest, 60), eda(begin, stop, 60)
    if e1[0] < 0.1 * (stop - begin):                                                 # less than 10% of the process: signal not used
        table[EXACT] = np.nan
        e1 = (e1[0], np.nan, np.nan, np.nan)
    if 10 * sum(w[1] for w in at_work) < 0.1 * (stop - begin):
        table["Heart rate"] = np.nan
        h1 = np.nan
    else:
        h1 = heart(at_work, 60)
    still = [w for w in at_work if w[6] < 0.05]
    levels = {"rest": dict(zip([*EXACT, "Heart rate"], [*e0[1:], heart(at_rest, 60)])), "process": dict(zip([*EXACT, "Heart rate"], [*e1[1:], h1])), "clean baseline": e0[0], "clean process": e1[0],
              "heart rate, hand still": heart(still, 30), "RMSSD": {q: (rmssd(at_rest, q, 60), rmssd(at_work, q, 60)) for q in (0.86, 0.98)}}

    # delay between hand motion and the size of the changes of the skin conductance
    lag = None
    if np.isfinite(e1[1]):
        energy_t, energy, speed_t, speed = [], [], [], []
        for u, v in acc:
            v = v - np.stack([zero_phase(v[:, k], 64, high=0.5) for k in range(3)], 1)
            energy_t.append(u), energy.append(uniform_filter1d((v ** 2).sum(1), 32))
        for u, x in signals["eda"]:
            speed_t.append(u), speed.append(np.abs(np.gradient(np.log(np.maximum(zero_phase(x, 4, high=1.0), 0.01)))))
        speed_t, speed = np.concatenate(speed_t), np.concatenate(speed)
        use = np.flatnonzero((speed_t > begin + 10) & (speed_t < stop - 10) & ok)
        hand = np.interp(speed_t[use], np.concatenate(energy_t), np.concatenate(energy))
        lag = [rho(hand, speed[use + k]) for k in range(-40, 41, 2)]
    return table, levels, lag, version


# Statistics --------------------------------------------------------------------------------------------------------------------------
def ranks(v):
    v = np.asarray(v, float)
    return np.array([(v < x).sum() + ((v == x).sum() + 1) / 2 for x in v]) if len(v) < 200 else pd.Series(v).rank().to_numpy()


def pearson(x, y):
    x, y = x - x.mean(), y - y.mean()
    s = (x * x).sum() * (y * y).sum()
    return (x * y).sum() / np.sqrt(s) if s > 0 else np.nan


def rho(x, y, *given):
    """Spearman correlation; with further variables, the partial correlation of the ranks (recursive formula)."""
    v = [np.asarray(q, float) for q in (x, y, *given)]
    ok = np.all(np.isfinite(v), axis=0)
    if ok.mean() < 0.5:
        return np.nan
    v = [ranks(q[ok]) for q in v]

    def partial(i, j, k):
        if not k:
            return pearson(v[i], v[j])
        a, b, c = partial(i, j, k[1:]), partial(i, k[0], k[1:]), partial(j, k[0], k[1:])
        return (a - b * c) / np.sqrt((1 - b * b) * (1 - c * c)) if max(b * b, c * c) < 1 - 1e-12 else np.nan
    return partial(0, 1, tuple(range(2, len(v))))


def wilcoxon(v):
    """Two-sided signed-rank test and rank-biserial r. Exact distribution of the rank sum given the observed ties (zeros are dropped)."""
    v = np.array([x for x in v if np.isfinite(x) and x != 0])
    r = np.round(2 * ranks(np.round(np.abs(v), 9))).astype(int)                      # doubled ranks are integers also with ties
    w, total = r[v > 0].sum(), r.sum()
    ways = np.zeros(total + 1)
    ways[0] = 1
    for k in r:
        ways[k:] = ways[k:] + ways[:len(ways) - k].copy()
    return min(1, 2 * ways[:min(w, total - w) + 1].sum() / 2.0 ** len(v)), (2 * w - total) / total


def summary(v):
    v = np.round([x for x in v if np.isfinite(x)], 4)                                 # the saved coefficients have four decimals
    p, effect = wilcoxon(v)
    return {"n": len(v), "decrease": int((v < 0).sum()), "increase": int((v > 0).sum()), "median": np.median(v), "p": p, "r": effect}


def kruskal(groups):
    r, sizes = ranks(np.concatenate(groups)), [len(g) for g in groups]
    n, cut = len(r), np.cumsum([0, *sizes])
    h = 12 / (n * (n + 1)) * sum(r[a:b].sum() ** 2 / (b - a) for a, b in zip(cut, cut[1:])) - 3 * (n + 1)
    _, t = np.unique(r, return_counts=True)
    return chi2.sf(h / (1 - (t ** 3 - t).sum() / (n ** 3 - n)), len(groups) - 1)


if __name__ == "__main__":
    report, failures = [], []

    def say(text):
        print(text)
        report.append(text)

    def check(name, ok, detail=""):
        failures.extend([] if ok else [name])
        say(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + detail if detail else ''}")

    ids = sorted(P)
    with ProcessPoolExecutor(6) as pool:
        result = dict(zip(ids, pool.map(participant, ids)))
    mine = pd.concat([r[0] for r in result.values()], ignore_index=True)
    folder = {p: (A / P[p]["notebook"]).parent / "outputs" for p in ids}
    saved = pd.concat([pd.read_csv(folder[p] / f"wristband_{p}.csv") for p in ids], ignore_index=True)
    S = {p: json.loads((folder[p] / f"wristband_{p}.json").read_text()) for p in ids}
    E = {p: json.loads((folder[p] / f"summary_{p}.json").read_text()) for p in ids}
    G = A / "group_results"

    say(f"== Values per assembly ({len(ids)} participants, {len(mine)} assemblies): second implementation from the raw files vs saved outputs")
    check("same participants and assemblies", (mine[["participant", "assembly"]].to_numpy() == saved[["participant", "assembly"]].to_numpy()).all())
    clock = saved["participant"].map(lambda p: E[p]["wristband_minus_eeg_s"])
    check("segment times", np.abs(mine["start"] - clock - saved["start_s"]).max() < 0.01 and np.abs(mine["duration"] - saved["duration_s"]).max() < 0.01, f"largest difference {np.abs(mine['start'] - clock - saved['start_s']).max():.4f} s")
    for m, column, tolerance in (("clean EDA (s)",) * 2 + (1.0,), ("EDA level",) * 2 + (0.002,), ("SCR rate",) * 2 + (0.05,), ("SCR amplitude",) * 2 + (0.002,), ("motion",) * 2 + (0.001,), ("temperature",) * 2 + (0.02,)):
        a, b = mine[m].to_numpy(float), saved[column].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b)
        d = np.abs(a - b)[both]
        scale = np.maximum(np.abs(b[both]), 1) if m == "EDA level" else 1
        check(m, (np.isfinite(a) == np.isfinite(b)).mean() > 0.995 and np.mean(d / scale <= tolerance) >= 0.99,
              f"available in {np.isfinite(a).sum()} and {np.isfinite(b).sum()} assemblies; median difference {np.median(d):.2g}, 99% below {np.quantile(d, 0.99):.2g}, largest {d.max():.2g}")
    a, b = mine["Heart rate"].to_numpy(float), saved["Heart rate"].to_numpy(float)
    both = np.isfinite(a) & np.isfinite(b)
    d = a[both] - b[both]
    check("heart rate with another beat detector", abs(np.median(d)) < 0.5 and np.quantile(np.abs(d), 0.95) < 5, f"available in {np.isfinite(a).sum()} and {np.isfinite(b).sum()} assemblies (both {both.sum()}); "
          f"median difference {np.median(d):+.2f} bpm, 95% within {np.quantile(np.abs(d), 0.95):.1f} bpm, r = {np.corrcoef(a[both], b[both])[0, 1]:.3f}")
    version = {p[:2] for p in ids if result[p][3] == {"11"} or result[p][3] == {11}}
    say(f"      device algorithm: {pd.Series([str(sorted(map(str, r[3]))) for r in result.values()]).value_counts().to_dict()}; version 11: {sorted(version)}")

    say("\n== Level at rest and during the process")
    for m, tolerance in (("EDA level", 0.01), ("SCR rate", 0.1), ("SCR amplitude", 0.01), ("Heart rate", 3.0)):
        for part in ("rest", "process"):
            a, b = np.array([result[p][1][part][m] for p in ids], float), np.array([np.nan if S[p][part][m] is None else S[p][part][m] for p in ids], float)
            both = np.isfinite(a) & np.isfinite(b)
            d = np.abs(a - b)[both]
            check(f"{m}, {part}", np.abs(np.isfinite(a).sum() - np.isfinite(b).sum()) <= (3 if m == "Heart rate" else 0) and np.quantile(d, 0.9) <= tolerance, f"n {np.isfinite(a).sum()} and {np.isfinite(b).sum()}, median difference {np.median(d):.2g}, largest {d.max():.2g}")

    modality = pd.read_excel(ROOT / "tipo secondary.xlsx")
    task = {int(str(a).strip().lstrip("P")): b for a, b in zip(modality.iloc[:, 0], modality.iloc[:, 1])}
    eeg = pd.concat([pd.read_csv(folder[p] / f"assemblies_{p}.csv") for p in ids], ignore_index=True)
    T = {p: q.reset_index(drop=True) for p, q in mine.groupby("participant")}
    Q = {p: q.reset_index(drop=True) for p, q in eeg.groupby("participant")}
    measures = [*EXACT, "Heart rate"]
    halves = lambda n: {"main": slice(None), "first half": slice(0, n // 2), "second half": slice(n // 2, None)}  # noqa: E731
    column = {"Hand motion": "motion", "Skin temperature": "temperature"}

    sensitive = []

    def compare(name, a, b, same_definition):
        """Number of participants, direction counts, median and p of both implementations.

        Same definition: the numbers must agree. Heart rate (another beat detector): the conclusion must agree, otherwise it is
        listed as dependent on the detector and is not used as a result.
        """
        text = lambda q: f"n {int(q['n'])}, {int(q['decrease'])}/{int(q['increase'])}, {q['median']:+.3f}, p {q['p']:.3g}"  # noqa: E731
        both = f"{text(a)}  |  saved {text(b)}"
        if same_definition:
            check(name, all(int(a[k]) == int(b[k]) for k in ("n", "decrease", "increase")) and abs(a["median"] - b["median"]) <= 0.002 and abs(a["p"] - b["p"]) <= max(0.005, 0.02 * b["p"]), both)
        elif (a["p"] < 0.05) != (b["p"] < 0.05) or (a["p"] < 0.05 and a["median"] * b["median"] < 0):
            sensitive.append(name)
            say(f"NOTE  {name} depends on the beat detector: {both}")
        else:
            say(f"SAME  {name}, conclusion with another beat detector: {both}")

    say("\n== Group statistics of the trends (n, decrease/increase, median rho, p)")
    trends = pd.read_csv(G / "wristband_trends.csv").set_index(["measure", "condition"])
    for m in [*measures, *column]:
        c = column.get(m, m)
        for condition in ("main", "first half", "second half"):
            values = [rho(t["assembly"][halves(len(t))[condition]], t[c][halves(len(t))[condition]]) for t in T.values()]
            compare(f"{m}, {condition}", summary(values), trends.loc[(m, condition)], m != "Heart rate")
        if m in measures:
            compare(f"{m}, motion removed", summary([rho(t["assembly"], t[m], t["motion"]) for t in T.values()]), trends.loc[(m, "motion removed")], m != "Heart rate")
            compare(f"{m}, second half, motion removed", summary([rho(*(t[c][halves(len(t))["second half"]] for c in ("assembly", m, "motion"))) for t in T.values()]), trends.loc[(m, "second half, motion removed")], m != "Heart rate")
            compare(f"{m}, temperature removed", summary([rho(t["assembly"], t[m], t["temperature"]) for t in T.values()]), trends.loc[(m, "temperature removed")], m != "Heart rate")
    wear = {p: S[p]["minutes_before_process"] for p in ids}
    for m in measures:
        late = {p: (t["start"] - t["start"].iloc[0]) / 60 + wear[p] >= 30 for p, t in T.items()}
        compare(f"{m}, after 30 min", summary([rho(t["assembly"][late[p]], t[m][late[p]]) if late[p].sum() >= 5 else np.nan for p, t in T.items()]), trends.loc[(m, "after 30 min")], m != "Heart rate")

    say("\n== Relation with assembly duration, EEG indicators and secondary task")
    duration = pd.read_csv(G / "wristband_duration.csv").set_index(["measure", "coefficient"])
    partial = {"raw": (), "assembly number removed": ("assembly",), "assembly number and motion removed": ("assembly", "motion")}
    for m in measures:
        for kind, given in partial.items():
            compare(f"{m}, duration, {kind}", summary([rho(t["duration"], t[m], *(t[g] for g in given)) for t in T.values()]), duration.loc[(m, kind)], m != "Heart rate")
    pairs = pd.read_csv(G / "wristband_eeg.csv").set_index(["measure", "indicator", "coefficient"])
    largest, wrong = 0, []
    for m in EXACT:
        for n in INDICATORS:
            for kind in ("raw", "assembly number removed"):
                a, b = summary([rho(Q[p][n], t[m], *([t["assembly"]] if kind != "raw" else [])) for p, t in T.items()]), pairs.loc[(m, n, kind)]
                largest = max(largest, abs(a["median"] - b["median"]))
                wrong += [] if a["n"] == b["n"] and abs(a["median"] - b["median"]) < 0.01 and abs(a["p"] - b["p"]) < 0.02 else [f"{m}-{n}-{kind}"]
    check("EDA measures vs EEG indicators, 36 coefficients", not wrong, f"largest difference of the medians {largest:.4f} {wrong}")
    significant = [f"{n} [{kind}] median {s['median']:+.2f} p {s['p']:.3f} (saved {pairs.loc[('Heart rate', n, kind), 'median']:+.2f}, {pairs.loc[('Heart rate', n, kind), 'p']:.3f})" for n in INDICATORS for kind in ("raw", "assembly number removed")
                   for s in [summary([rho(Q[p][n], t["Heart rate"], *([t["assembly"]] if kind != "raw" else [])) for p, t in T.items()])] if min(s["p"], pairs.loc[("Heart rate", n, kind), "p"]) < 0.05]
    say(f"      heart rate vs EEG, p < 0.05 with either detector: {significant}")
    table = pd.read_csv(G / "wristband_modality.csv").set_index("measure")
    for m in [*measures, "Hand motion"]:
        c = column.get(m, m)
        value = {p: rho(t["assembly"], t[c]) for p, t in T.items()}
        groups = [[value[p] for p in ids if task[int(p[:2])] == k and np.isfinite(value[p])] for k in ("NoSecondary", "Audio", "Move_A", "Move_B")]
        p_mine, p_saved = kruskal(groups), table.loc[f"Trend: {m}", "p"]
        check(f"{m}, secondary task", abs(p_mine - p_saved) < 0.005 if m != "Heart rate" else (p_mine < 0.05) == (p_saved < 0.05), f"p {p_mine:.3f}, saved {p_saved:.3f}")

    say("\n== Change from rest and comparison of the signals (rank-biserial r)")
    sensitivity = pd.read_csv(G / "signal_sensitivity.csv").set_index("indicator")
    for m in measures:
        a = [(result[p][1]["process"][m] - result[p][1]["rest"][m]) / (1 if m == "SCR rate" else result[p][1]["rest"][m] / 100) for p in ids]
        s, saved_row = summary(a), sensitivity.loc[m]
        check(f"{m}, rest vs process", abs(s["r"] - saved_row["rest: r"]) < 0.03 and abs(s["n"] - saved_row["rest: n"]) <= 2, f"n {s['n']}, {s['decrease']}/{s['increase']}, median {s['median']:+.1f}, p {s['p']:.2g}, r {s['r']:+.2f}  |  saved n {saved_row['rest: n']:.0f}, p {saved_row['rest: p']:.2g}, r {saved_row['rest: r']:+.2f}")
    for n in INDICATORS:
        level = summary([np.nan if E[p]["process_level"]["baseline-normalised (main)"][n] is None else E[p]["process_level"]["baseline-normalised (main)"][n] for p in ids])
        trend = {k: summary([rho(np.arange(len(q))[halves(len(q))[k]], q[n][halves(len(q))[k]]) if np.isfinite(rho(np.arange(len(q)), q[n])) else np.nan for q in Q.values()]) for k in ("main", "second half")}
        s = sensitivity.loc[n]
        check(f"{n}: rest, trend, second half", max(abs(level["r"] - s["rest: r"]), abs(trend["main"]["r"] - s["trend: r"]), abs(trend["second half"]["r"] - s["second half: r"])) < 0.03,
              f"r {level['r']:+.2f}, {trend['main']['r']:+.2f}, {trend['second half']['r']:+.2f}  |  saved {s['rest: r']:+.2f}, {s['trend: r']:+.2f}, {s['second half: r']:+.2f}")
    a = [(result[p][1]["heart rate, hand still"] / result[p][1]["rest"]["Heart rate"] - 1) * 100 for p in ids]
    s = summary(a)
    say(f"      heart rate with a still hand, another detector: n {s['n']}, {s['decrease']}/{s['increase']}, median {s['median']:+.1f}%, p {s['p']:.2g}")

    say("\n== RMSSD from the steepest upstroke (another point of the pulse and another detector)")
    for q in (0.86, 0.98):
        ratio = np.array([r[1]["RMSSD"][q][1] / r[1]["RMSSD"][q][0] for r in result.values()])
        ratio = ratio[np.isfinite(ratio)]
        say(f"      pulse limit {q}: process/rest median {np.median(ratio):.2f} (n {len(ratio)}, above 1 in {(ratio > 1).sum()})")
    say("\n== Hand motion and changes of the skin conductance")
    L = np.array([r[2] for r in result.values() if r[2] is not None])
    delay = np.arange(-10, 10.1, 0.5)[L.argmax(1)]
    say(f"      {len(L)} participants, largest correlation at a delay within 0.5 s in {(np.abs(delay) <= 0.5).sum()}; median rho {np.median(L[:, 20]):.2f} at 0 s, {np.median(L[:, 26]):.2f} at 3 s, {np.median(L[:, 10]):.2f} at -5 s")
    say("\nHeart rate conclusions that depend on the beat detector (not used as results): " + ("; ".join(sensitive) or "none"))
    say(f"{'ALL CHECKS PASSED' if not failures else str(len(failures)) + ' CHECKS FAILED: ' + '; '.join(failures)}")
    (G / "wristband_check.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
