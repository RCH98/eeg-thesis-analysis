"""How much does hand motion change the heart rate and RMSSD measured by wristband.py? A test in which the true values are known.

The clean resting pulse of every participant is used as the truth. An artifact is added to it, built from the hand acceleration of
the same participant during the assemblies: one random direction, 0.25-4 Hz (the band of the exported pulse signal), scaled to the
standard deviation of the pulse signal recorded at the same moment of the process. Beats and quality are then computed with
wristband.py, and the values of the accepted windows are compared with the truth.

Writes  group_results/wristband_known_truth.csv (one row per 10-s window)
Usage   python3 tools/wristband_known_truth.py     (about 20 s)
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import signal

import wristband as W

REPEATS = 12                      # different stretches of the process added to the same resting pulse


def run(pid):
    (rest_start, rest_end), assemblies, _ = W.segments(pid)
    (t, bvp), (t_acc, acc) = W.read(pid, "bvp"), W.read(pid, "accelerometer")
    s = max((p for p in W.pieces(t, W.BVP_HZ)), key=lambda p: min(t[p.stop - 1], rest_end) - max(t[p.start], rest_start))
    s = slice(max(s.start, np.searchsorted(t, rest_start)), min(s.stop, np.searchsorted(t, rest_end)))    # longest piece without gaps
    time, rest = t[s] - t[s.start], bvp[s]
    starts = np.arange(2, time[-1] - W.WINDOW_S - 2, W.WINDOW_S)
    clean = W.beats(time, rest)
    truth = [W.pulse_window(*clean, a, a + W.WINDOW_S) for a in starts]
    rng = np.random.default_rng(int(pid[:2]))
    process = (assemblies["start"].iloc[0], assemblies["end"].iloc[-1])
    rows = []
    for k in range(min(REPEATS, int((process[1] - process[0]) // time[-1]))):
        moment = process[0] + k * time[-1] + time
        hand = np.column_stack([np.interp(moment, t_acc, a) for a in acc.T])
        direction = rng.normal(size=3)
        artifact = signal.sosfiltfilt(signal.butter(2, (0.25, 4), "band", fs=W.BVP_HZ, output="sos"), hand @ direction)
        artifact *= np.std(np.interp(moment, t, bvp)) / np.std(artifact)
        disturbed = W.beats(time, rest + artifact)
        for i, (a, true) in enumerate(zip(starts, truth)):
            if true["plausible"] and true["pulse_r"] >= 0.95:
                w = W.pulse_window(*disturbed, a, a + W.WINDOW_S)
                rows.append({"participant": pid, "repeat": k, "window": i, "pulse_r": w["pulse_r"], "plausible": w["plausible"], "hr": w["hr"], "true_hr": true["hr"],
                             "ssd": w["ssd"], "n_differences": w["n_differences"], "true_ssd": true["ssd"], "true_n_differences": true["n_differences"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with ProcessPoolExecutor(W.WORKERS) as pool:
        table = pd.concat(pool.map(run, W.PARTICIPANTS), ignore_index=True)
    table.round(4).to_csv(W.PROJECT / "group_results" / "wristband_known_truth.csv", index=False)
    rms = lambda q, k: np.sqrt(q[f"{k}ssd"].sum() / q[f"{k}n_differences"].sum())  # noqa: E731
    print(len(table), "windows of", table["participant"].nunique(), "participants")
    for limit in (0.86, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99):
        q = table[table["plausible"] & (table["pulse_r"] >= limit)]
        print(f"r >= {limit}: accepted {100 * len(q) / len(table):.1f}%, RMSSD measured/true {rms(q, '') / rms(q, 'true_'):.2f}, heart rate more than 5 bpm wrong in {100 * (q['hr'] - q['true_hr']).abs().gt(5).mean():.0f}%")
