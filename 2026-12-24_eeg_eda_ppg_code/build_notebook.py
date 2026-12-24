"""Builds 02_eeg_cleaning_and_indicators.ipynb (same layout as notebook 01)."""
import json
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

md(r"""
# EEG cleaning, regional indicators and baseline normalisation — participant {PARTICIPANT}

**Thesis:** *Analysis of neurophysiological signals for cognitive state assessment in industrial tasks*

This notebook continues `01_eeg_exploration_and_preprocessing.ipynb` and follows the same order. It answers the supervisor's comments:

| Comment | Where it is handled |
|---|---|
| Missing or wrong start/end markers: find them, correct them, report them | Section 2 (marker log) |
| 1. Bandpass filtering does not remove ocular, muscle or movement artifacts; use the baseline as reference | Sections 4–5 |
| 2. Quality legend 1 optimal, 2 fair, 3 bad, 4 saturated | Section 3 |
| 3.1 Why average all 12 channels? Use channels or regions of interest (ROIs) | Section 6 |
| 3.2–3.3 Which features relate to workload/fatigue; combined indicators | Section 6 |
| 3.4 Standardise to the baseline (Balconi et al., 2026) | Section 6 |
| 4. Analyse the whole assembly process; single assemblies for interpretation | Sections 2 and 7 |
| 6. Experimental context | Below |
| Interval between baseline and first assembly was training: exclude it | Section 2 |
| Code 2: explain how it is handled | Sections 3 and 7 |
| Compare the baseline normalisation with log power and relative power | Sections 6–7 |
| Relate assembly completion time to the indicators | Section 7 |
| Consistent criteria for signal quality and missing data; keep track of unavailable electrodes | Settings, Sections 5–6 |

To run it, set the location of the shared data folder (see the first code cell). Required packages: NumPy, pandas, SciPy, Matplotlib and IPython.
""")

md(r"""
## Experimental context and sources

Participants assembled a **diaphragm water pump** together with a collaborative robot in a repetitive process. Capponi et al. (2024) describe the same products and workstation: the experiment took place in the Mind4Lab of Politecnico di Torino, and collaborative assemblies used a **Universal Robots UR3** cobot. The cobot took pick-and-place tasks of heavier, more rigid components. Most participants also performed a secondary task (audio or movement); participants are compared by type of secondary task in the group analysis, not in this notebook.

**Sources used in this notebook**

- Bitbrain, *SennsLite Software User Guide* v1.3.2. Diadem EEG unit is µV (§8.5.1). Quality values: 1 optimal, 2 fair, 3 bad, 4 saturated, one per channel in channel order (§8.5.3). Reception vs corrected timestamps (§8.6).
- Balconi et al. (2026), *EEG Oscillatory Dynamics During Real-World Goal-Oriented Praxis Actions*, *Brain Sciences* 16(5):441, §2.3. Rejection of (i) large peak-to-peak amplitude, (ii) abrupt non-physiological transients, (iii) blinks/eye movements on frontal electrodes, (iv) sustained high-frequency (muscle) activity. 2-s epochs, FFT with Hamming window. Bands delta 0.5–3.5, theta 4–7.5, alpha 8–12.5, beta 13–30 Hz. Normalisation `(PSD_task − PSD_baseline) / PSD_baseline` per electrode, using an eyes-open baseline processed exactly like the task. ROIs built from electrode groups.
- Capponi, Gervasi, Mastrogiacomo and Franceschini (2024), *International Journal of Production Research* 62(14):5315–5335, doi:10.1080/00207543.2023.2291519. Assembly setting.

The literature on the workload and fatigue indicators of Section 6 is reviewed in Chapter 2 of the thesis.
""")

md(r"""
## Method and assumptions

- **Timeline.** The role of every segment (baseline, assembly 1, 2, …) comes from the corrected tags prepared by the research group (`tags_corretti.csv`); its start and end times come from the EEG markers, or from the corrected tag when the EEG marker is missing. The interval between the baseline and the first assembly was training and is excluded. The **whole process** runs from the first assembly start to the last assembly end.
- **Quality codes** are applied to the EEG after re-timing them (Section 3). Codes 3–4 and missing reports exclude data. Code 2 is kept in the main analysis and dropped in a sensitivity check.
- **Filtering:** 1–45 Hz zero-phase Butterworth (as in notebook 01) plus a 50 Hz notch for residual mains interference.
- **Artifact rules** are applied to 2-s epochs per electrode, as in Balconi et al. Each limit is a multiple of the participant's own baseline. Prefrontal electrodes (AF7, Fp1, Fp2, AF8) are used to detect blinks; they are not used for workload indicators. Epochs with a blink are excluded at the prefrontal **and frontal** electrodes, as in Balconi et al.
- **Indicators** use absolute band power per electrode, normalised to the baseline and then averaged within fixed ROIs. The 12-channel relative-power mean of notebook 01 is kept only as a comparison.
- **Missing data.** The same criteria apply to every participant: an *electrode* is used if it has at least 60 s of clean baseline and keeps at least 10% of the process; an *assembly mean* needs at least 20 s of clean data; a *trend* needs valid means in at least half of the assemblies. An indicator without usable electrodes is missing for that participant only.
- All numbers are for one participant and are descriptive. They do not by themselves establish workload, fatigue or learning.
""")

code(r'''
import os
from pathlib import Path

# Folder with the shared project data ("Database_EEG" and "Database Empatica EDA PPG"). It is read from the environment
# variable EEG_DATA_ROOT, or from a text file data_root.txt in the project folder, so no personal path is stored here.
_root_file = next((d / "data_root.txt" for d in [Path.cwd(), *Path.cwd().parents] if (d / "data_root.txt").exists()), None)
DATA_ROOT = Path(os.environ.get("EEG_DATA_ROOT") or (_root_file.read_text(encoding="utf-8").strip() if _root_file else "."))
# EEG export to analyse: folder with diadem_eeg.csv, diadem_imu.csv, diadem_quality.csv, userMarker.csv, info.json
DATA_DIR = "{DATA_DIR}"
# Corrected tags of the wristband recording, prepared by the research group: role and time of every segment
CORRECTED_TAGS_FILE = "{TAGS_FILE}"
# Further exports of the same session, in time order, when the recording was stopped and restarted. [] if none
EXTRA_DATA_DIRS = {EXTRA_DIRS}

# Settings used throughout the notebook
EPOCH_S = 2                     # Balconi et al. (2026): 2-s epochs
FILTER_BAND_HZ = (1.0, 45.0)    # as in notebook 01
FILTER_ORDER = 4
NOTCH_HZ, NOTCH_Q = 50.0, 30.0  # mains interference
BANDS = {"delta": (1.0, 3.5), "theta": (4.0, 7.5), "alpha": (8.0, 12.5), "beta": (13.0, 30.0)}  # Balconi; delta starts at 1 Hz because of the filter

# Artifact limits, as multiples of the participant's median value at rest (baseline)
AMPLITUDE_X_BASELINE = 3        # peak-to-peak amplitude          -> Balconi criterion (i)
JUMP_X_BASELINE = 5             # largest sample-to-sample change -> criterion (ii)
MUSCLE_X_BASELINE = 10          # 20-45 Hz power (≈3x in amplitude) -> criterion (iv)
BLINK_X_BASELINE_SD = 8         # blink peak vs robust SD of the resting prefrontal signal -> criterion (iii); applied to prefrontal and frontal electrodes
SATURATION_UV = 100_000         # amplifier limit is about ±102,070 µV (Section 4)
MOVEMENT_DEG_S = 20             # head rotation used only to describe movement, never to reject data
STRICT_MUSCLE_X_BASELINE = 3    # stricter muscle limit, used only in a sensitivity check

# Criteria for missing data, the same for every participant
MARKER_MATCH_S = 10             # an EEG marker belongs to a corrected tag if they are at most 10 s apart
MIN_BASELINE_EPOCHS = 30        # electrode: at least 60 s of clean baseline ...
MIN_PROCESS_RETAINED = 0.10     # ... and at least 10% of the process retained
MIN_EPOCHS_PER_ASSEMBLY = 10    # assembly mean: at least 20 s of clean data
MIN_SHARE_OF_ASSEMBLIES = 0.5   # trend: valid means in at least half of the assemblies

ROIS = {"Prefrontal": ["AF7", "Fp1", "Fp2", "AF8"],  # blink detection only
        "Frontal": ["F3", "F4"],
        "Parietal": ["P3", "P4", "P7", "P8"],
        "Occipital": ["O1", "O2"]}
''')

md("## 1. Load and validate the recording\n\nSame checks as notebook 01: sampling rates, missing values, regular timestamps and EEG/IMU packet alignment. Lost packets are listed rather than stopping the analysis.")

code(r'''
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from scipy import signal
from scipy.stats import spearmanr

DATA_DIR = DATA_ROOT / DATA_DIR
assert (DATA_DIR / "info.json").exists(), "No SennsLite export found: check DATA_ROOT (data_root.txt or EEG_DATA_ROOT)."
plt.rcParams.update({"font.size": 10, "figure.dpi": 110})

metadata = json.loads((DATA_DIR / "info.json").read_text(encoding="utf-8"))
signal_info = {item["id"]: item for item in metadata["signals"]}
participant_id = signal_info["diadem_eeg"]["subject_id"]
fs = int(signal_info["diadem_eeg"]["sampling_rate"])
imu_fs = int(signal_info["diadem_imu"]["sampling_rate"])
channels = signal_info["diadem_eeg"]["signal_loc"][:12]
eeg_columns = [f"ch{i + 1}-{name}" for i, name in enumerate(channels)]

eeg = pd.read_csv(DATA_DIR / "diadem_eeg.csv")
imu = pd.read_csv(DATA_DIR / "diadem_imu.csv")
quality = pd.read_csv(DATA_DIR / "diadem_quality.csv")
markers = pd.read_csv(DATA_DIR / "userMarker.csv")

# A restarted recording continues on the same clock. Append each continuation export; the unrecorded interval
# becomes a packet gap (sequence numbers are shifted so the gap counts as lost packets and its epochs are excluded).
for extra in (DATA_ROOT / d for d in EXTRA_DATA_DIRS):
    eeg2, imu2 = pd.read_csv(extra / "diadem_eeg.csv"), pd.read_csv(extra / "diadem_imu.csv")
    gap_s = (imu2["timestamp"].iloc[0] - imu["timestamp"].iloc[-1]) / 1e6
    shift = imu["sequenceNumber"].iloc[-1] + round(gap_s * imu_fs) - imu2["sequenceNumber"].iloc[0]
    eeg2["sequenceNumber"] += shift
    imu2["sequenceNumber"] += shift
    eeg = pd.concat([eeg, eeg2], ignore_index=True)
    imu = pd.concat([imu, imu2], ignore_index=True)
    quality = pd.concat([quality, pd.read_csv(extra / "diadem_quality.csv")], ignore_index=True)
    markers = pd.concat([markers, pd.read_csv(extra / "userMarker.csv")], ignore_index=True)
    print(f"Appended {extra.parent.name}: recording resumed after {gap_s:.1f} s without data.")

assert list(eeg.columns[:12]) == eeg_columns, "Channel order differs from info.json."
raw = eeg[eeg_columns].to_numpy(dtype=float)              # µV (SennsLite guide §8.5.1)
start_us = eeg["timestamp"].iloc[0]
t = (eeg["timestamp"].to_numpy() - start_us) / 1e6         # seconds from the first EEG sample
assert np.isfinite(raw).all(), "Missing or infinite EEG values."
samples_per_packet = fs // imu_fs
assert (eeg["sequenceNumber"].to_numpy().reshape(-1, samples_per_packet) == imu["sequenceNumber"].to_numpy()[:, None]).all()

# Lost packets (possible when the export comes only from the Bluetooth stream): the time step jumps
gap_rows = np.flatnonzero(np.diff(t) > 1.5 / fs)                # last row before each gap
seq_jumps = np.diff(imu["sequenceNumber"].to_numpy())
assert (seq_jumps >= 1).all() and (seq_jumps > 1).sum() == len(gap_rows), "Timestamp gaps and packet gaps disagree."
assert np.allclose(np.delete(np.diff(t), gap_rows), 1 / fs, atol=0.1 / fs), "Irregular sampling outside packet gaps."
data_gaps = pd.DataFrame({"time_s": t[gap_rows].round(2), "missing_ms": ((np.diff(t)[gap_rows] - 1 / fs) * 1e3).round(1),
                          "missing_packets": seq_jumps[seq_jumps > 1] - 1})
print(f"Lost packets: {int(data_gaps.missing_packets.sum())} in {len(data_gaps)} gaps"
      + (f" (total {data_gaps.missing_ms.sum():.0f} ms); epochs containing a gap are excluded in Section 5." if len(data_gaps) else "."))
if len(data_gaps):
    display(data_gaps)

# Head rotation speed (gyroscope, IMU channels 4-6, °/s)
rotation = np.linalg.norm(imu[["ch4", "ch5", "ch6"]].to_numpy(), axis=1)
imu_t = (imu["timestamp"].to_numpy() - start_us) / 1e6

display(pd.DataFrame({
    "stream": ["EEG", "IMU", "Quality reports", "Markers"],
    "rows": [len(eeg), len(imu), len(quality), len(markers)],
    "rate_hz": [fs, imu_fs, round(1 / np.median(np.diff(quality["timestamp"]) / 1e6), 2), "-"],
    "duration_min": [round(t[-1] / 60, 2), round(imu_t[-1] / 60, 2), "-", "-"],
}))
print(f"{len(imu):,} packets of {samples_per_packet} EEG samples + 1 IMU sample, aligned by sequence number. EEG unit: µV.")
''')

md("## 2. Experimental timeline: baseline, whole process and assemblies\n\nThe experimenter marked every start and end twice: with a key in the EEG software and with a tag on the wristband. Some EEG markers are missing, repeated or made with the wrong key. The research group provides a corrected list of the wristband tags with an explicit role for each one (`tags_corretti.csv`), so:\n\n1. the **role** of every segment (baseline, assembly 1, 2, …) comes from the corrected tags;\n2. its **start and end times** come from the EEG markers, or from the corrected tag if there is no EEG marker of that type within 10 s;\n3. every difference is listed in the **marker log** below. The original files are not changed.\n\nThe table adds head movement, which confirms that the baseline is still.")

code(r'''
# EEG markers (value1: 0 = start, 1 = end) and corrected tags, both in seconds from the first EEG sample
marker_t = (markers["timestamp"].to_numpy(float) - start_us) / 1e6
marker_is_end = markers["value1"].to_numpy() == 1
tags = pd.read_csv(DATA_ROOT / CORRECTED_TAGS_FILE)
events = tags["event_type"].str.strip().tolist()                     # baseline_start, baseline_end, assembly_1_start, ...
tag_t = (tags["timestamp_us"].to_numpy(float) - start_us) / 1e6

# The two clocks differ by a constant: take the offset that brings most tags within 2 s of an EEG marker, then refine it
offsets = (tag_t[:, None] - marker_t[None, :]).ravel()
n_match = [(np.abs((tag_t - o)[:, None] - marker_t[None, :]).min(1) < 2).sum() for o in offsets]
clock_offset = offsets[int(np.argmax(n_match))]
residual = (tag_t - clock_offset) - marker_t[np.abs((tag_t - clock_offset)[:, None] - marker_t[None, :]).argmin(1)]
clock_offset += np.median(residual[np.abs(residual) < 2])
tag_t = tag_t - clock_offset
eeg_clock = signal_info["diadem_eeg"]["internal"]                    # the headset also stores its own UTC time
clock_difference = clock_offset - (eeg_clock["utc"]["t0"] - eeg_clock["t0"]) / 1e6
lag = np.abs(tag_t[:, None] - marker_t[None, :]).min(1)
print(f"{len(tag_t)} corrected tags, {len(marker_t)} EEG markers. Wristband clock minus headset UTC clock: {clock_difference:+.1f} s (removed). "
      f"{np.mean(lag < 5):.0%} of the tags lie within 5 s of an EEG marker (median distance {np.median(lag):.1f} s).")

# Time of every start and end: EEG marker of the same type if there is one close enough, otherwise the corrected tag
time_of, log, used = {}, [], []
for event, x in zip(events, tag_t):
    same = np.flatnonzero(marker_is_end == event.endswith("_end"))
    other = np.flatnonzero(marker_is_end != event.endswith("_end"))
    i, j = same[np.abs(marker_t[same] - x).argmin()], other[np.abs(marker_t[other] - x).argmin()]
    d_same, d_other = marker_t[i] - x, marker_t[j] - x
    if abs(d_other) < 1 and abs(d_same) > 5:
        time_of[event] = marker_t[j]
        used.append(j)
        log.append([marker_t[j], event, "EEG marker made with the wrong key", "EEG marker time used"])
    elif abs(d_same) <= MARKER_MATCH_S:
        time_of[event] = marker_t[i]
        used.append(i)
    else:
        time_of[event] = x
        log.append([x, event, "EEG marker missing" if abs(d_same) > 30 else f"EEG marker {d_same:+.0f} s from the corrected tag", "corrected tag used"])
assert len(used) == len(set(used)), "One EEG marker was assigned to two events."

names = ["baseline"] + [f"assembly_{i}" for i in range(1, sum(e.startswith("assembly") for e in events) // 2 + 1)]
segments = pd.DataFrame({"start_s": [time_of[f"{n}_start"] for n in names], "end_s": [time_of[f"{n}_end"] for n in names]})
segments.insert(0, "segment", np.arange(1, len(segments) + 1))
assert (segments["end_s"] > segments["start_s"]).all() and (segments["start_s"].to_numpy()[1:] >= segments["end_s"].to_numpy()[:-1]).all()

for k in sorted(set(range(len(marker_t))) - set(used)):              # EEG markers that match no corrected tag
    x = marker_t[k]
    inside = [n for n, a, b in zip(names, segments["start_s"], segments["end_s"]) if a <= x <= b]
    after = [n for n, b in zip(names, segments["end_s"]) if b < x]
    where = f"during {inside[0]}" if inside else (f"after {after[-1]}" if after else "before the baseline")
    log.append([x, where, f"extra {'end' if marker_is_end[k] else 'start'} marker", "ignored"])
marker_log = pd.DataFrame(sorted(log), columns=["time_s", "event", "problem", "action"]).round({"time_s": 1})
segments["duration_s"] = segments["end_s"] - segments["start_s"]
segments["pause_before_s"] = segments["start_s"] - segments["end_s"].shift()
segments["rotation_median_deg_s"] = [np.median(rotation[(imu_t >= a) & (imu_t < b)]) for a, b in zip(segments["start_s"], segments["end_s"])]
segments["rotation_p95_deg_s"] = [np.quantile(rotation[(imu_t >= a) & (imu_t < b)], 0.95) for a, b in zip(segments["start_s"], segments["end_s"])]
segments["time_moving_pct"] = [100 * np.mean(rotation[(imu_t >= a) & (imu_t < b)] > MOVEMENT_DEG_S) for a, b in zip(segments["start_s"], segments["end_s"])]
segments["role"] = ["Baseline (eyes-open, still)"] + [f"Assembly {i}" for i in range(1, len(segments))]
display(segments.round(1))
print("Marker log:" if len(marker_log) else "Marker log: every corrected tag has its EEG marker and no EEG marker is left over.")
if len(marker_log):
    display(marker_log)
# Still baseline: clearly less head rotation than during the assemblies, or very little rotation in absolute terms
still = (segments["rotation_median_deg_s"].iloc[0] < 0.75 * segments["rotation_median_deg_s"].iloc[1:].median()
         or segments["rotation_median_deg_s"].iloc[0] < 1.5)
print(f"Segment 1: {segments.duration_s.iloc[0]:.0f} s, median head rotation {segments.rotation_median_deg_s.iloc[0]:.2f} °/s "
      f"vs {segments.rotation_median_deg_s.iloc[1:].median():.2f} °/s in later segments; moving > {MOVEMENT_DEG_S} °/s for "
      f"{segments.time_moving_pct.iloc[0]:.1f}% of the time (later segments {segments.time_moving_pct.iloc[1:].median():.1f}%) -> "
      + ("consistent with a still baseline." if still else "NOT clearly still: check the baseline before using it."))
long_gaps = segments.loc[segments["pause_before_s"] > 120, ["segment", "pause_before_s"]]
for row in long_gaps.itertuples():
    if row.segment == 2:
        print(f"Interval of {row.pause_before_s / 60:.1f} min between the baseline and the first assembly: training, excluded from the analysis.")
    else:
        print(f"Pause of {row.pause_before_s / 60:.1f} min before assembly {row.segment - 1}.")
''')

md("**Reading the table.** A still baseline shows much lower head rotation than the assemblies, which matches the supervisor's description (participant still, eyes open). The interval between the baseline and the first assembly was used for training (supervisor), so it is excluded: the analysis starts at the first assembly.")

code(r'''
baseline = segments.iloc[0]
assemblies = segments.iloc[1:].reset_index(drop=True)
assemblies["assembly"] = np.arange(1, len(assemblies) + 1)
PROCESS_START, PROCESS_END = assemblies["start_s"].iloc[0], assemblies["end_s"].iloc[-1]
print(f"Baseline: {baseline.start_s:.1f}-{baseline.end_s:.1f} s ({baseline.duration_s:.0f} s)")
print(f"Whole process: {PROCESS_START:.1f}-{PROCESS_END:.1f} s ({(PROCESS_END - PROCESS_START) / 60:.1f} min), "
      f"{len(assemblies)} assemblies, median duration {assemblies.duration_s.median():.0f} s, "
      f"median pause {assemblies.pause_before_s.iloc[1:].median():.0f} s")

fig, ax = plt.subplots(figsize=(12, 3))
ax.plot(imu_t / 60, rotation, color="0.6", lw=0.4)
ax.axvspan(baseline.start_s / 60, baseline.end_s / 60, color="#2a8a5c", alpha=0.25, label="Baseline")
for row in assemblies.itertuples():
    ax.axvspan(row.start_s / 60, row.end_s / 60, color="#4c78a8", alpha=0.18, label="Assembly" if row.assembly == 1 else None)
ax.set(ylim=(0, 60), xlabel="Minutes from recording start", ylabel="Head rotation (°/s)",
       title=f"Recording timeline: baseline, {len(assemblies)} assemblies and head movement")
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()
''')

md(r"""
## 3. Apply device quality codes

Legend from the supervisor and the SennsLite guide: **1 optimal, 2 fair, 3 bad, 4 saturated**. Quality columns follow the EEG channel order.

**Timing.** Each quality timestamp equals the *reception* time of one EEG data packet (`timestampReception`), not the corrected EEG time. The guide (§8.6) explains that reception times carry transmission delay. Each report is therefore placed at the corrected time of its packet. It applies to the EEG received since the previous report, about 2.5 s. Samples more than two report intervals from the next report are marked *unknown* and excluded.

**Use of the codes.** Codes 3, 4 and unknown exclude the data. Code 2 is **never** excluded in the main analysis. In the sensitivity check "code 1 only", an electrode's 2-s epoch is also excluded if any of its samples has code 2.
""")

code(r'''
reception = eeg["timestampReception"].to_numpy()
row_of_reception = {int(r): i for i, r in enumerate(reception) if np.isfinite(r)}
print("Quality timestamps that equal an EEG packet reception time:",
      f"{np.mean([ts in row_of_reception for ts in quality['timestamp']]):.0%}")

# EEG row of the last sample in each reported packet
report_row = np.array([row_of_reception[ts] for ts in quality["timestamp"]]) + samples_per_packet - 1
delay_ms = (quality["timestamp"].to_numpy() - eeg["timestamp"].to_numpy()[report_row]) / 1e3
print(f"Reception delay of quality reports: median {np.median(delay_ms):.0f} ms, max {delay_ms.max():.0f} ms")

codes = quality[[f"value{i}" for i in range(1, 13)]].to_numpy()
next_report = np.searchsorted(report_row, np.arange(len(eeg)), side="left")   # first report at or after each sample
has_report = next_report < len(report_row)
max_gap = 2 * np.median(np.diff(report_row))
next_report = next_report.clip(max=len(report_row) - 1)
current = has_report & ((report_row[next_report] - np.arange(len(eeg))) < max_gap)
sample_quality = np.zeros(raw.shape, dtype=int)                                 # 0 = unknown
sample_quality[current] = codes[next_report[current]]

legend = {0: "unknown", 1: "optimal", 2: "fair", 3: "bad", 4: "saturated"}
quality_time = pd.DataFrame({name: [(sample_quality[:, i] == c).mean() * 100 for c in legend] for i, name in enumerate(channels)},
                            index=[f"{c} {legend[c]}" for c in legend]).T
display(quality_time.round(2).rename_axis("channel (% of recording time)"))
''')

code(r'''
worst = quality_time[["2 fair", "3 bad", "4 saturated", "0 unknown"]].sum(1).sort_values(ascending=False)
print("Electrodes with the most time not optimal (%):", worst.head(4).round(1).to_dict())
''')

md(r"""
## 4. Inspect saturation and filter EEG

Notebook 01 found samples near ±102,070 µV for participant 01EDOPEL. The same limit on several electrodes points to the amplifier's input range, so such samples are **clipped**. The cell below counts them and their device quality codes for this recording.

The 1–45 Hz filter of notebook 01 leaves strong 50 Hz mains interference on several electrodes. A 50 Hz notch is added. The table shows the share of 4-s windows in which the 49.5–50.5 Hz band carries more than half of the 1–100 Hz power.
""")

code(r'''
saturated = np.abs(raw) >= SATURATION_UV
print("Samples beyond ±100,000 µV:", {c: int(n) for c, n in zip(channels, saturated.sum(0)) if n})
print("Their device quality codes:", {int(c): int(n) for c, n in zip(*np.unique(sample_quality[saturated], return_counts=True))})

bandpass = signal.butter(FILTER_ORDER, FILTER_BAND_HZ, btype="bandpass", fs=fs, output="sos")
filtered_only = signal.sosfiltfilt(bandpass, raw, axis=0)
b, a = signal.iirnotch(NOTCH_HZ, NOTCH_Q, fs=fs)
filtered = signal.filtfilt(b, a, filtered_only, axis=0)

def line_noise_share(x, window_s=4):
    n = len(x) // (window_s * fs)
    f, p = signal.periodogram(x[: n * window_s * fs].reshape(n, window_s * fs, -1), fs, window="hann", axis=1)
    return p[:, (f >= 49.5) & (f <= 50.5)].sum(1) / p[:, (f >= 1) & (f <= 100)].sum(1)

display(pd.DataFrame({"1-45 Hz only": (line_noise_share(filtered_only) > 0.5).mean(0) * 100,
                      "1-45 Hz + 50 Hz notch": (line_noise_share(filtered) > 0.5).mean(0) * 100},
                     index=channels).round(1).T.rename_axis("% of 4-s windows dominated by 50 Hz"))

# Example: a quiet baseline second on P4 before and after the notch
i0 = int(np.searchsorted(t, baseline.start_s + 60))
seg = slice(i0, i0 + fs)
fig, ax = plt.subplots(figsize=(11, 3))
ax.plot(np.arange(fs) / fs, filtered_only[seg, channels.index("P4")], color="0.6", lw=0.8, label="1-45 Hz")
ax.plot(np.arange(fs) / fs, filtered[seg, channels.index("P4")], color="#1769aa", lw=1, label="1-45 Hz + 50 Hz notch")
ax.set(title="P4, one second of the baseline", xlabel="Seconds", ylabel="µV")
ax.legend()
plt.tight_layout()
plt.show()
''')

md(r"""
## 5. Detect contaminated epochs and problematic channels

The recording is cut into 2-s epochs. An electrode's epoch is excluded when any rule below applies. Each rule follows one of Balconi et al.'s rejection criteria. Limits are set from this participant's **baseline**, as the supervisor suggested: the baseline was recorded at rest with eyes open, so it shows the electrode's normal range.

| Rule | Excludes the epoch when | Electrodes |
|---|---|---|
| Data gap | the epoch spans lost packets | all electrodes |
| Device quality | any sample has code 3, 4 or unknown | that electrode |
| Saturation | any raw sample is beyond ±100,000 µV | that electrode |
| Amplitude (i) | peak-to-peak > 3 × the baseline median | that electrode |
| Jump (ii) | largest sample-to-sample change > 5 × the baseline median | that electrode |
| Blink (iii) | the 1–10 Hz mean of AF7/Fp1/Fp2/AF8 rises > 8 robust SDs of the baseline | prefrontal and frontal electrodes (AF7, Fp1, Fp2, AF8, F3, F4) |
| Muscle (iv) | 20–45 Hz power > 10 × the baseline median | that electrode |

Head rotation is reported alongside but never excludes task data alone, because normal assembly movement would otherwise remove most of the task. In the baseline, however, epochs with head movement are left out of the resting reference, because the baseline is meant to be still. Excluded epochs remain as gaps on every time axis.

**Why blinks are also excluded at F3/F4.** Balconi et al. reject blinks "affecting frontal electrodes", which include F3 and F4. The amplitude rule alone does not catch them: Section 6 shows that theta at F3/F4 is much higher in epochs with a blink that pass all the other rules. Since people also blink more during the task than at rest, frontal theta would otherwise partly measure blinking.
""")

code(r'''
E = EPOCH_S * fs
n_epochs = len(raw) // E
epoch_start = t[: n_epochs * E : E]
X = filtered[: n_epochs * E].reshape(n_epochs, E, 12)
moving = np.array([np.quantile(rotation[(imu_t >= s) & (imu_t < s + EPOCH_S)], 0.95) for s in epoch_start]) > MOVEMENT_DEG_S
in_baseline = (epoch_start >= baseline.start_s) & (epoch_start + EPOCH_S <= baseline.end_s)
print(f"Baseline epochs with head movement above {MOVEMENT_DEG_S} °/s: {(in_baseline & moving).sum()} of {in_baseline.sum()}; "
      "they are not used as the resting reference.")
in_baseline &= ~moving                                          # still baseline only
in_process = (epoch_start >= PROCESS_START) & (epoch_start + EPOCH_S <= PROCESS_END)

peak_to_peak = np.ptp(X, axis=1)
largest_jump = np.abs(np.diff(X, axis=1)).max(axis=1)
f_ep, psd_ep = signal.periodogram(X, fs, window="hamming", axis=1)               # 0.5 Hz resolution
df = f_ep[1] - f_ep[0]
muscle_power = psd_ep[:, (f_ep >= 20) & (f_ep <= 45)].sum(1) * df

prefrontal = [channels.index(c) for c in ROIS["Prefrontal"]]
frontal = [channels.index(c) for c in ROIS["Frontal"]]
blink_band = signal.butter(FILTER_ORDER, (1, 10), btype="bandpass", fs=fs, output="sos")
eye = signal.sosfiltfilt(blink_band, raw[:, prefrontal], axis=0).mean(1)
rest = eye[slice(*np.searchsorted(t, [baseline.start_s, baseline.end_s]))]
eye_sd = 1.4826 * np.median(np.abs(rest - np.median(rest)))
eye_epochs = eye[: n_epochs * E].reshape(n_epochs, E)
blink = (eye_epochs.max(1) - np.median(eye_epochs, 1)) > BLINK_X_BASELINE_SD * eye_sd

device_bad = np.isin(sample_quality[: n_epochs * E], [0, 3, 4]).reshape(n_epochs, E, 12).any(1)
reference = in_baseline[:, None] & ~device_bad                 # baseline epochs with acceptable device quality
use_all = reference.sum(0) < MIN_BASELINE_EPOCHS              # too few: fall back to every baseline epoch
reference[:, use_all] = in_baseline[:, None]

def baseline_median(v):
    return np.array([np.median(v[reference[:, i], i]) for i in range(12)])

print("Electrodes whose baseline was mostly bad quality (limits use all baseline epochs):",
      [c for c, u in zip(channels, use_all) if u] or "none")
gap_epoch = np.zeros(n_epochs, bool)
gap_epoch[(gap_rows // E)[gap_rows // E < n_epochs]] = True
rules = {
    "data_gap": np.repeat(gap_epoch[:, None], 12, axis=1),
    "device_quality": device_bad,
    "saturation": saturated[: n_epochs * E].reshape(n_epochs, E, 12).any(1),
    "amplitude": peak_to_peak > AMPLITUDE_X_BASELINE * baseline_median(peak_to_peak),
    "jump": largest_jump > JUMP_X_BASELINE * baseline_median(largest_jump),
    "blink": np.zeros((n_epochs, 12), bool),
    "muscle": muscle_power > MUSCLE_X_BASELINE * baseline_median(muscle_power),
}
rules["blink"][:, prefrontal + frontal] = blink[:, None]
excluded = np.any(np.stack(list(rules.values())), axis=0)
other_rules = np.any(np.stack([m for name, m in rules.items() if name != "blink"]), axis=0)

# Sensitivity checks: each changes one choice of the main cleaning
code1_only = excluded | (sample_quality[: n_epochs * E] == 2).reshape(n_epochs, E, 12).any(1)                # code 2 also excluded
strict_muscle = excluded | (muscle_power > STRICT_MUSCLE_X_BASELINE * baseline_median(muscle_power))          # stricter muscle limit
blinks_kept = excluded.copy()
blinks_kept[:, frontal] = other_rules[:, frontal]                                                             # blinks not excluded at F3/F4
blinks_out_everywhere = excluded | blink[:, None]                                                             # blinks excluded at every electrode

print(f"Blink threshold {BLINK_X_BASELINE_SD * eye_sd:.0f} µV; blinks in {blink[in_baseline].mean():.0%} of baseline "
      f"and {blink[in_process].mean():.0%} of process epochs")
limits = pd.DataFrame({"amplitude_uV": AMPLITUDE_X_BASELINE * baseline_median(peak_to_peak),
                       "jump_uV": JUMP_X_BASELINE * baseline_median(largest_jump),
                       "muscle_uV2": MUSCLE_X_BASELINE * baseline_median(muscle_power)}, index=channels)
display(limits.round(1).T.rename_axis("limits from the baseline"))
''')

md("### How much data each rule removes\n\nPercent of epochs excluded by each rule during the whole process; rules can overlap. The last rows give the retained time.")

code(r'''
per_rule = pd.DataFrame({name: m[in_process].mean(0) * 100 for name, m in rules.items()}, index=channels).T
per_rule.loc["retained % (codes 1-2)"] = (~excluded[in_process]).mean(0) * 100
per_rule.loc["retained % (code 1 only)"] = (~code1_only[in_process]).mean(0) * 100
per_rule.loc["retained % in baseline"] = (~excluded[in_baseline]).mean(0) * 100
display(per_rule.round(1))

roi_retained = pd.DataFrame({roi: [(~excluded[in_process][:, [channels.index(c) for c in members]]).any(1).mean() * 100,
                                   (~excluded[in_process][:, [channels.index(c) for c in members]]).all(1).mean() * 100]
                             for roi, members in ROIS.items()}, index=["at least one electrode clean %", "all electrodes clean %"])
display(roi_retained.round(1))
print(f"Epochs with head rotation > {MOVEMENT_DEG_S} °/s: {moving[in_process].mean():.1%} of the process. "
      f"Posterior epochs excluded during them: {excluded[in_process & moving][:, 6:].mean():.0%}, "
      f"otherwise: {excluded[in_process & ~moving][:, 6:].mean():.0%}")

# Problematic channels: share of process epochs lost to non-blink rules
lost = pd.Series(other_rules[in_process].mean(0) * 100, index=channels).round(1)
print("Process epochs lost to non-blink rules (%):", lost.to_dict())
print("Electrodes above 50% (review before excluding for the session):", list(lost[lost > 50].index) or "none")
''')

code(r'''
# Exclusion map over the whole recording
reason = np.zeros((n_epochs, 12))
for k, name in enumerate(["muscle", "blink", "jump", "amplitude", "saturation", "device_quality", "data_gap"], start=1):
    reason[rules[name]] = k
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
colors = ["#234e70", "#e4a14e", "#9467bd", "#d62728", "#e377c2", "#111111", "#a53350", "#ffd400"]
names = ["retained", "muscle", "blink", "jump", "amplitude", "saturation", "device quality", "data gap"]
fig, ax = plt.subplots(figsize=(13, 4))
ax.imshow(reason.T, aspect="auto", interpolation="nearest", cmap=ListedColormap(colors), vmin=-0.5, vmax=7.5,
          extent=[0, epoch_start[-1] / 60, 11.5, -0.5])
ax.set_yticks(range(12), channels)
for x in (baseline.start_s, baseline.end_s, PROCESS_START, PROCESS_END):
    ax.axvline(x / 60, color="white", lw=1.5)
ax.set(xlabel="Minutes from recording start", title="Why each 2-s epoch was excluded (white lines: baseline and process limits)")
ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(colors, names)], ncol=8, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
plt.tight_layout()
plt.show()
''')

md("The **baseline row** shows how much clean rest data each electrode has. Electrodes with little clean baseline have a weak resting reference; Section 6 leaves them out of the normalised indicators.")

md("### Examples\n\nThree process windows of 6 s: filtered EEG with excluded epochs shaded red, and head rotation below. Check by eye that the rules remove visible artifacts and keep clean signal.")

code(r'''
def show_window(start_s, title):
    a, b = np.searchsorted(t, [start_s, start_s + 6])            # sample positions, valid also after a data gap
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [5, 1]})
    for i, name in enumerate(channels):
        offset = (11 - i) * 150
        ax.plot(t[a:b] - start_s, np.clip(filtered[a:b, i], -220, 220) + offset, lw=0.6, color="#1f2d3d")
        for e in range(a // E, b // E + 1):
            if e < n_epochs and excluded[e, i]:
                lo, hi = max(epoch_start[e], start_s), min(epoch_start[e] + EPOCH_S, start_s + 6)
                ax.fill_between([lo - start_s, hi - start_s], offset - 75, offset + 75, color="#d62728", alpha=0.15, lw=0)
    ax.set_yticks([(11 - i) * 150 for i in range(12)], channels)
    ax.set_title(title + " (red = excluded epoch; trace clipped at ±220 µV for display)")
    m = (imu_t >= start_s) & (imu_t < start_s + 6)
    ax2.plot(imu_t[m] - start_s, rotation[m], color="#3d6780")
    ax2.set(xlabel="Seconds", ylabel="°/s")
    plt.tight_layout()
    plt.show()

for label, candidates in [("Blink", in_process & blink & ~rules["muscle"][:, 6:].any(1)),
                          ("Head movement", in_process & moving),
                          ("Clean signal", in_process & ((~excluded[:, 4:]).sum(1) == (~excluded[in_process][:, 4:]).sum(1).max()))]:
    idx = np.flatnonzero(candidates)
    if len(idx):
        show_window(epoch_start[idx[len(idx) // 3]] - 2, label)        # a fixed, reproducible example
    else:
        print(f"No {label.lower()} example in this recording.")
''')

md(r"""
## 6. Channel, ROI and baseline-normalised indicators

**Why not the 12-channel mean?** Notebook 01 averaged relative power over all 12 electrodes. That has three problems:

1. It mixes regions that respond differently. Frontal theta and posterior alpha are expected to move in opposite directions with workload.
2. It includes the prefrontal electrodes, where blinks dominate the low frequencies.
3. Relative bands must sum to 1, so a rise in delta from blinks or movement automatically lowers theta and alpha.

Here, absolute power is computed per electrode and per 2-s epoch. Each value is expressed as fractional change from that electrode's baseline mean, as in Balconi et al. (§2.3):

`change = (power_task − power_baseline) / power_baseline`

The changes are then averaged over the clean electrodes of each ROI. ROIs adapt Balconi's grouping to the electrodes the Diadem actually records. Fz, Pz and the central and temporal sites do not exist on this device.

**Candidate indicators** (selection to be justified with the workload/fatigue literature in the thesis):

| Indicator | Definition | Usual interpretation to be checked |
|---|---|---|
| Frontal theta | theta change, F3/F4 | rises with mental workload and time on task |
| Parietal alpha | alpha change, P3/P4/P7/P8 | falls with workload; rises with fatigue or disengagement |
| Occipital alpha | alpha change, O1/O2 | as parietal alpha, also sensitive to visual input |
| Theta/alpha ratio | frontal theta ÷ parietal alpha | combined workload index |
| Engagement index | β ÷ (α + θ), parietal | engagement; beta is sensitive to muscle artifacts |
| Fatigue index | (θ + α) ÷ β, parietal | fatigue |

The two beta-based indices are only interpretable where muscle activity has been removed. Computed on the same region, they are the inverse of each other: they are reported under both names used in the literature, but they are **one** piece of evidence, not two.

Combined ratios are computed from ROI absolute power in the same epoch. They are then normalised to the same ratio computed on the baseline.

**Alternative normalisations (sensitivity analyses).** Log power: `10·log10(power)` minus its baseline mean, in dB. Relative power: band power divided by the total power of the four bands (1–30 Hz) of the same electrode and epoch, as difference from the baseline.
""")

code(r'''
band_power = {band: psd_ep[:, (f_ep >= lo) & (f_ep <= hi)].sum(1) * df for band, (lo, hi) in BANDS.items()}
clean_baseline = in_baseline[:, None] & ~excluded

# Do blinks reach F3/F4? Theta in epochs with / without a blink, among process epochs that pass all the other rules
theta_blink_ratio = {}
for name in ["F3", "F4", "P3", "P4"]:
    i = channels.index(name)
    ok = in_process & ~other_rules[:, i]
    with_blink, without = band_power["theta"][ok & blink, i], band_power["theta"][ok & ~blink, i]
    theta_blink_ratio[name] = np.median(with_blink) / np.median(without) if min(len(with_blink), len(without)) >= 50 else np.nan
print("Theta with a blink / without a blink:", {k: f"{v:.1f}x" for k, v in theta_blink_ratio.items()},
      f"| epochs with a blink: baseline {blink[in_baseline].mean():.0%}, process {blink[in_process].mean():.0%}")

def usable_electrodes(mask):
    """Electrodes with enough clean baseline and enough of the process retained (criteria in the settings)."""
    return ((in_baseline[:, None] & mask).sum(0) >= MIN_BASELINE_EPOCHS) & (mask[in_process].mean(0) >= MIN_PROCESS_RETAINED)

def roi_mean(values, roi, mask):
    idx = [channels.index(c) for c in ROIS[roi]]
    v = np.where(mask[:, idx], values[:, idx], np.nan)
    return np.nanmean(v, axis=1)

import warnings
warnings.simplefilter("ignore", RuntimeWarning)   # empty means become NaN on purpose (excluded data)

def build_indicators(mask):
    use = usable_electrodes(mask)
    mask = mask & use[None, :]                                  # electrodes that do not meet the criteria are left out
    base = {band: np.array([p[in_baseline & mask[:, i], i].mean() if use[i] else np.nan for i in range(12)])
            for band, p in band_power.items()}
    change = {band: (p - base[band]) / base[band] for band, p in band_power.items()}
    roi_abs = lambda band, roi: roi_mean(band_power[band], roi, mask)  # noqa: E731
    ratios = {
        "Theta/alpha ratio": roi_abs("theta", "Frontal") / roi_abs("alpha", "Parietal"),
        "Engagement index": roi_abs("beta", "Parietal") / (roi_abs("alpha", "Parietal") + roi_abs("theta", "Parietal")),
        "Fatigue index": (roi_abs("theta", "Parietal") + roi_abs("alpha", "Parietal")) / roi_abs("beta", "Parietal"),
    }
    out = pd.DataFrame({
        "Frontal theta": roi_mean(change["theta"], "Frontal", mask),
        "Parietal alpha": roi_mean(change["alpha"], "Parietal", mask),
        "Occipital alpha": roi_mean(change["alpha"], "Occipital", mask),
        **{name: r / np.nanmean(r[in_baseline]) - 1 for name, r in ratios.items()},  # baseline epochs where this ratio exists
    })
    out.insert(0, "time_s", epoch_start)
    return out, change

with np.errstate(invalid="ignore", divide="ignore"):
    indicators, change = build_indicators(~excluded)
    indicators_code1, _ = build_indicators(~code1_only)
    indicators_no_cleaning, _ = build_indicators(np.ones_like(excluded))
    indicators_blinks_kept, _ = build_indicators(~blinks_kept)
    indicators_blinks_out, _ = build_indicators(~blinks_out_everywhere)
    indicators_strict_muscle, change_strict_muscle = build_indicators(~strict_muscle)
INDICATORS = list(indicators.columns[1:])

RATIO_DEFS = {
    "Theta/alpha ratio": lambda f: f("theta", "Frontal") / f("alpha", "Parietal"),
    "Engagement index": lambda f: f("beta", "Parietal") / (f("alpha", "Parietal") + f("theta", "Parietal")),
    "Fatigue index": lambda f: (f("theta", "Parietal") + f("alpha", "Parietal")) / f("beta", "Parietal"),
}

def build_alternatives(mask):
    """Sensitivity analyses: the same clean epochs and electrodes, two other normalisations."""
    mask = mask & usable_electrodes(mask)[None, :]
    base_of = lambda v: np.nanmean(np.where(in_baseline[:, None] & mask, v, np.nan), axis=0)  # noqa: E731
    # (a) log power: 10*log10 band power minus its baseline mean, per electrode -> dB vs baseline
    dlog = {b: 10 * np.log10(p) - base_of(10 * np.log10(p)) for b, p in band_power.items()}
    roi_abs = lambda band, roi: roi_mean(band_power[band], roi, mask)  # noqa: E731
    log_ratio = lambda r: 10 * np.log10(r) - np.nanmean(10 * np.log10(r)[in_baseline])  # noqa: E731
    log_df = pd.DataFrame({
        "Frontal theta": roi_mean(dlog["theta"], "Frontal", mask),
        "Parietal alpha": roi_mean(dlog["alpha"], "Parietal", mask),
        "Occipital alpha": roi_mean(dlog["alpha"], "Occipital", mask),
        **{n: log_ratio(d(roi_abs)) for n, d in RATIO_DEFS.items()}})
    # (b) relative power: band power / total power of the four bands (1-30 Hz) of the same electrode and epoch
    total = sum(band_power.values())
    rel = {b: p / total for b, p in band_power.items()}
    roi_rel = lambda band, roi: roi_mean(rel[band], roi, mask)  # noqa: E731
    rel_band = lambda band, roi: (roi_rel(band, roi) - np.nanmean(roi_rel(band, roi)[in_baseline])) * 100  # noqa: E731
    rel_df = pd.DataFrame({
        "Frontal theta": rel_band("theta", "Frontal"),            # percentage points vs baseline
        "Parietal alpha": rel_band("alpha", "Parietal"),
        "Occipital alpha": rel_band("alpha", "Occipital"),
        **{n: (d(roi_rel) / np.nanmean(d(roi_rel)[in_baseline]) - 1) * 100 for n, d in RATIO_DEFS.items()}})  # % vs baseline
    return log_df, rel_df

with np.errstate(invalid="ignore", divide="ignore"):
    indicators_log, indicators_rel = build_alternatives(~excluded)
    _, indicators_rel_strict_muscle = build_alternatives(~strict_muscle)

def fatigue_index(roi):
    """(theta + alpha) / beta of one region, relative to its baseline mean (main cleaning)."""
    mask = ~excluded & usable_electrodes(~excluded)[None, :]
    ratio = roi_mean(band_power["theta"] + band_power["alpha"], roi, mask) / roi_mean(band_power["beta"], roi, mask)
    return ratio / np.nanmean(ratio[in_baseline]) - 1
fatigue_by_region = {roi: fatigue_index(roi) for roi in ["Frontal", "Parietal", "Occipital"]}
UNITS = {"baseline-normalised (main)": "% vs baseline", "log power": "dB vs baseline",
         "relative power": "bands: percentage points vs baseline; ratios: % vs baseline"}

# Channel-level view: mean change from baseline over the whole process, clean epochs only
channel_view = pd.DataFrame({band: np.nanmean(np.where(~excluded[in_process], change[band][in_process], np.nan), axis=0) * 100
                             for band in BANDS}, index=channels)
display(channel_view.round(0).T.rename_axis("% change from baseline, whole process"))
n_clean_base = clean_baseline.sum(0)
print("Clean baseline epochs per electrode:", dict(zip(channels, n_clean_base.tolist())))
usable = pd.Series(usable_electrodes(~excluded), index=channels)
ANALYSIS_ELECTRODES = ROIS["Frontal"] + ROIS["Parietal"] + ROIS["Occipital"]
print("Electrodes that do not meet the criteria (left out of the indicators):", [c for c in ANALYSIS_ELECTRODES if not usable[c]] or "none")
def posterior_beta_change(ch):
    v = np.nanmean(np.where(~(strict_muscle if ch is change_strict_muscle else excluded)[in_process], ch["beta"][in_process], np.nan), axis=0) * 100
    return pd.Series(v, index=channels)[ROIS["Parietal"] + ROIS["Occipital"]].median()
posterior_beta, posterior_beta_strict = posterior_beta_change(change), posterior_beta_change(change_strict_muscle)
print(f"Median posterior beta change from baseline: {posterior_beta:+.0f}% (with the stricter muscle limit {posterior_beta_strict:+.0f}%). "
      "Part of the increase is muscle activity, so the beta-based indices need caution.")
''')

md("**Comparison with notebook 01.** The same assemblies summarised with the old indicator (relative power averaged over 12 channels, no cleaning) and with the new regional indicators.")

code(r'''
total = sum(band_power.values())
old_rel = {band: (p / total).mean(1) for band, p in band_power.items()}  # 12-channel mean relative power, no cleaning

def per_assembly(series_by_name):
    """Mean of every series in each assembly; missing when the assembly has less than 20 s of clean data."""
    rows = []
    for row in assemblies.itertuples():
        m = (epoch_start >= row.start_s) & (epoch_start + EPOCH_S <= row.end_s)
        rows.append({"assembly": row.assembly, **{k: np.nanmean(v[m]) if np.isfinite(v[m]).sum() >= MIN_EPOCHS_PER_ASSEMBLY else np.nan
                                                  for k, v in series_by_name.items()}})
    return pd.DataFrame(rows).set_index("assembly")

comparison = per_assembly({"old: theta rel. (12 ch)": old_rel["theta"], "old: alpha rel. (12 ch)": old_rel["alpha"],
                           "old: delta rel. (12 ch)": old_rel["delta"],
                           "new: frontal theta": indicators["Frontal theta"].to_numpy(),
                           "new: parietal alpha": indicators["Parietal alpha"].to_numpy()})
display(comparison.round(3).T)
''')

md(r"""
## 7. Indicator evolution across the whole assembly process

All indicators share one elapsed-time axis from the first assembly start to the last assembly end. Shaded bands are the assemblies; white gaps between them are pauses. Dots are clean 2-s epochs, the line is a 60-s rolling median (drawn only where at least 20 s of that minute is clean), and diamonds are assembly means. Gaps in the line are excluded data.
""")

code(r'''
elapsed_min = (epoch_start - PROCESS_START) / 60
proc_idx = np.flatnonzero(in_process)
fig, axes = plt.subplots(len(INDICATORS), 1, figsize=(13, 2.3 * len(INDICATORS)), sharex=True)
for ax, name in zip(axes, INDICATORS):
    y = indicators[name].to_numpy() * 100
    ax.set_title(name, loc="left", fontsize=10)
    if np.isnan(y[proc_idx]).all():
        ax.text(0.5, 0.5, "Not available: no electrode of this region meets the criteria",
                transform=ax.transAxes, ha="center", va="center", color="#a53350")
        continue
    ax.scatter(elapsed_min[proc_idx], y[proc_idx], s=2, color="0.75")
    series = pd.Series(y[proc_idx], index=pd.to_timedelta(epoch_start[proc_idx], unit="s"))
    rolling = series.rolling("60s", min_periods=10, center=True).median()       # needs 20 s of clean data per minute
    ax.plot(elapsed_min[proc_idx], rolling.to_numpy(), color="#1769aa", lw=1.2)
    for row in assemblies.itertuples():
        a, b = (row.start_s - PROCESS_START) / 60, (row.end_s - PROCESS_START) / 60
        ax.axvspan(a, b, color="#4c78a8", alpha=0.08)
        m = (epoch_start >= row.start_s) & (epoch_start + EPOCH_S <= row.end_s)
        if np.isfinite(y[m]).sum() >= MIN_EPOCHS_PER_ASSEMBLY:
            ax.plot((a + b) / 2, np.nanmean(y[m]), "D", color="#d1495b", ms=4)
    ax.axhline(0, color="k", lw=0.6)
    lo, hi = np.nanpercentile(y[proc_idx], [2, 98])
    ax.set(ylim=(lo, hi), ylabel="% vs baseline")
axes[-1].set_xlabel("Minutes from the start of the first assembly")
for row in assemblies.itertuples():
    axes[0].text(((row.start_s + row.end_s) / 2 - PROCESS_START) / 60, axes[0].get_ylim()[1], str(row.assembly), ha="center", va="bottom", fontsize=7)
plt.tight_layout()
plt.show()
''')

md("### Assembly-level summary and robustness\n\nOne value per assembly, with duration and head movement to help separate practice and movement from workload or fatigue. Spearman's ρ measures the monotonic trend across the assemblies. It is computed with the main cleaning, with five other cleaning choices (code 1 only; no cleaning, as in notebook 01; blinks not excluded at F3/F4; blinks excluded at all electrodes; stricter muscle limit) and with the two alternative normalisations. With one participant, this is descriptive only.")

code(r'''
summary = per_assembly({name: indicators[name].to_numpy() * 100 for name in INDICATORS})
summary.insert(0, "duration_s", assemblies.set_index("assembly")["duration_s"])
summary.insert(1, "rotation_p95", assemblies.set_index("assembly")["rotation_p95_deg_s"])
summary["clean posterior epochs %"] = [
    (~excluded[(epoch_start >= r.start_s) & (epoch_start + EPOCH_S <= r.end_s)][:, 6:]).mean() * 100 for r in assemblies.itertuples()]
display(summary.round(1))

num = summary.index.to_numpy().astype(float)
dur = summary["duration_s"].to_numpy()

def enough(*series):
    """Assemblies where every series is valid; None if they are less than half of the assemblies."""
    ok = np.all([np.isfinite(v) for v in series], axis=0)
    return ok if ok.mean() >= MIN_SHARE_OF_ASSEMBLIES else None

def spearman(x, y):
    ok = enough(x, y)
    return np.nan if ok is None else spearmanr(x[ok], y[ok])[0]

CONDITIONS = {"main cleaning": indicators, "code 1 only": indicators_code1, "no cleaning": indicators_no_cleaning,
              "blinks kept at F3/F4": indicators_blinks_kept, "blinks excluded at all electrodes": indicators_blinks_out,
              "stricter muscle limit": indicators_strict_muscle,
              "log power": indicators_log, "relative power": indicators_rel}
trend = {}
for label, table in CONDITIONS.items():
    means = per_assembly({name: table[name].to_numpy() for name in INDICATORS})
    trend[label] = [spearman(num, means[name].to_numpy()) for name in INDICATORS]
display(pd.DataFrame(trend, index=INDICATORS).round(2).rename_axis("Spearman ρ with assembly number"))
region_means = per_assembly(fatigue_by_region)
fatigue_region_rho = {roi: spearman(num, region_means[roi].to_numpy()) for roi in fatigue_by_region}
# How closely does beta follow muscle-range power (30.5-45 Hz) from one assembly to the next?
muscle_range = psd_ep[:, (f_ep >= 30.5) & (f_ep <= 45)].sum(1) * df
kept = ~excluded & usable_electrodes(~excluded)[None, :]
pm = per_assembly({"beta": roi_mean(band_power["beta"], "Parietal", kept), "muscle range": roi_mean(muscle_range, "Parietal", kept)})
beta_muscle_rho = spearman(pm["beta"].to_numpy(), pm["muscle range"].to_numpy())
print(f"Parietal beta vs 30.5-45 Hz power across assemblies: ρ = {beta_muscle_rho:.2f}")
print("Fatigue index by region, ρ with assembly number:", {k: f"{v:+.2f}" for k, v in fatigue_region_rho.items()})
duration_rho = spearmanr(num, dur)[0]
rotation_rho = spearmanr(num, summary["rotation_p95"])[0]
print(f"Assembly duration vs assembly number: ρ = {duration_rho:.2f}; head rotation vs assembly number: ρ = {rotation_rho:.2f}")

# Mean level over the whole process under each normalisation (clean epochs only)
level = pd.DataFrame({label: [np.nanmean(t[n].to_numpy()[in_process]) * (100 if label.startswith("baseline") else 1) for n in INDICATORS]
                      for label, t in [("baseline-normalised (main)", indicators), ("log power", indicators_log), ("relative power", indicators_rel),
                                       ("baseline-normalised, stricter muscle limit", indicators_strict_muscle),
                                       ("relative power, stricter muscle limit", indicators_rel_strict_muscle)]},
                     index=INDICATORS)
display(level.round(2).rename_axis("mean over the process"))
print("Units:", UNITS)

# Performance: assembly completion time vs indicators. Both change with practice, so the partial correlation
# controls for assembly number (Spearman ranks, then residuals on assembly number).
def partial_spearman(x, y, z):
    ok = enough(x, y, z)
    if ok is None:
        return np.nan
    rx, ry, rz = (pd.Series(v[ok]).rank().to_numpy() for v in (x, y, z))
    residual_of = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)  # noqa: E731
    return np.corrcoef(residual_of(rx), residual_of(ry))[0, 1]
blinks_kept_means = per_assembly({n: indicators_blinks_kept[n].to_numpy() for n in INDICATORS})
strict_means = per_assembly({n: indicators_strict_muscle[n].to_numpy() for n in INDICATORS})
duration_link = pd.DataFrame({
    "ρ with duration": [spearman(dur, summary[n].to_numpy()) for n in INDICATORS],
    "partial ρ (assembly number removed)": [partial_spearman(dur, summary[n].to_numpy(), num) for n in INDICATORS],
    "partial ρ, blinks kept at F3/F4": [partial_spearman(dur, blinks_kept_means[n].to_numpy(), num) for n in INDICATORS],
    "ρ with duration, stricter muscle limit": [spearman(dur, strict_means[n].to_numpy()) for n in INDICATORS],
    "partial ρ, stricter muscle limit": [partial_spearman(dur, strict_means[n].to_numpy(), num) for n in INDICATORS]},
    index=INDICATORS)
display(duration_link.round(2).rename_axis("assembly completion time vs indicator"))

# What drives the beta-based indices? The slow waves (theta + alpha) and beta of the parietal region, taken separately
def parietal_change(power, mask):
    mask = mask & usable_electrodes(mask)[None, :]
    rest_power = np.nanmean(np.where(in_baseline[:, None] & mask, power, np.nan), axis=0)
    return roi_mean(power / rest_power - 1, "Parietal", mask)

components = {}
for label, mask in [("main cleaning", ~excluded), ("stricter muscle limit", ~strict_muscle)]:
    parts = per_assembly({"theta + alpha": parietal_change(band_power["theta"] + band_power["alpha"], mask),
                          "beta": parietal_change(band_power["beta"], mask)})
    for name in parts:
        v = parts[name].to_numpy()
        components[f"{name}, {label}"] = {"trend": spearman(num, v), "duration": spearman(dur, v), "duration, partial": partial_spearman(dur, v, num)}
display(pd.DataFrame(components).T.round(2).rename_axis("parietal power relative to rest (ρ)"))

# Power of every band in every region and assembly, relative to rest: used to relate the EEG bands to the wristband signals.
# Only the part of gamma below the filter limit is available (30.5-45 Hz), and it is mostly muscle activity.
def region_change(power, roi, mask=~excluded):
    mask = mask & usable_electrodes(mask)[None, :]
    rest_power = np.nanmean(np.where(in_baseline[:, None] & mask, power, np.nan), axis=0)
    return (roi_mean(power / rest_power, roi, mask) - 1) * 100

band_means = per_assembly({f"{band} {roi.lower()}": region_change(power, roi) for band, power in {**band_power, "gamma": muscle_range}.items()
                           for roi in ["Frontal", "Parietal", "Occipital"]})

''')

md("## Interim report for the supervisor")

code(r'''
retained = per_rule.loc["retained % (codes 1-2)"]
roi_all = roi_retained.loc["all electrodes clean %"]
first_last = summary[INDICATORS].iloc[:3].mean() - summary[INDICATORS].iloc[-3:].mean()
report = f"""
**Participant:** {participant_id}

**Timeline.** The baseline ({baseline.start_s:.0f}–{baseline.end_s:.0f} s) has head rotation
(median) of {baseline.rotation_median_deg_s:.2f} °/s against {assemblies.rotation_median_deg_s.median():.2f} °/s during assemblies,
{"consistent with the eyes-open still baseline." if still else "which is **not clearly lower**: the participant also moved during the baseline."} The whole process runs from {PROCESS_START:.0f} s to {PROCESS_END:.0f} s
({(PROCESS_END - PROCESS_START) / 60:.1f} min) and contains {len(assemblies)} assemblies (median {assemblies.duration_s.median():.0f} s). Marker problems found and resolved with the corrected tags: {len(marker_log)} (see the marker log).

**Quality codes.** Quality timestamps are packet reception times; they were moved to the corrected EEG time before use.
Codes 3–4 and missing reports exclude data; code 2 is kept, and excluded only in a sensitivity check.

**Artifacts.** A 50 Hz notch was added. Two-second epochs were excluded for bad device quality, saturation, large amplitude,
abrupt jumps, blinks or muscle activity, using limits taken from the baseline. Blinks were detected in
{blink[in_process].mean():.0%} of process epochs. Retained process time ranges from {retained.min():.0f}% ({retained.idxmin()}) to
{retained.max():.0f}% ({retained.idxmax()}). All frontal electrodes are clean together in {roi_all['Frontal']:.0f}% of
epochs, all parietal in {roi_all['Parietal']:.0f}%.
Electrodes that do not meet the criteria (60 s of clean baseline, 10% of the process): {', '.join(c for c in ANALYSIS_ELECTRODES if not usable[c]) or 'none'}.
Electrodes losing more than half of the process to non-blink rules (to review): {', '.join(lost[lost > 50].index) or 'none'}.

**Indicators.** Band power is computed per electrode, normalised to the baseline as in Balconi et al. (2026), and averaged
within frontal (F3, F4), parietal (P3, P4, P7, P8) and occipital (O1, O2) regions, using only electrodes that meet the criteria. Six indicators are plotted over the whole process.
Trends across the {len(assemblies)} assemblies (Spearman ρ, main cleaning): {', '.join(f"{n} {r:+.2f}" if np.isfinite(r) else f"{n} not available" for n, r in zip(INDICATORS, trend['main cleaning']))}.
Without cleaning, the trend changes sign for {', '.join(n for n, m, u in zip(INDICATORS, trend['main cleaning'], trend['no cleaning']) if np.isfinite(m) and np.isfinite(u) and np.sign(m) != np.sign(u)) or 'no indicator'}, so the artifact handling changes the conclusions.
Assembly duration shows {'no clear' if abs(duration_rho) < 0.3 else ('a decreasing' if duration_rho < 0 else 'an increasing')} trend (ρ = {duration_rho:.2f}) and head rotation ρ = {rotation_rho:.2f}.
These results are descriptive for one participant; practice, movement and time on task must be considered before
interpreting workload or fatigue. Beta rose by about {posterior_beta:.0f}% over posterior electrodes compared with rest,
partly muscle activity, so the beta-based indices need caution.

**Normalisation.** Trends with log power: {', '.join(f"{n} {r:+.2f}" if np.isfinite(r) else f"{n} n/a" for n, r in zip(INDICATORS, trend['log power']))};
with relative power: {', '.join(f"{n} {r:+.2f}" if np.isfinite(r) else f"{n} n/a" for n, r in zip(INDICATORS, trend['relative power']))}.

**Unmarked intervals.** The interval before the first assembly ({', '.join(f"{g / 60:.0f} min" for g in long_gaps.pause_before_s) or 'none'}) was training (supervisor) and is excluded.
"""
display(Markdown(report))
''')

md("## Saved outputs\n\nKey numbers and the per-assembly table are saved in `outputs/` next to this notebook, so all participants can be compared and analysed together later. Only derived values are saved, no raw data.")

code(r'''
out_dir = Path("outputs")
out_dir.mkdir(exist_ok=True)
finite = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)  # noqa: E731
participant_summary = {
    "participant": participant_id,
    "sd_card_data": bool(signal_info["diadem_eeg"]["status"].get("sd_data_read", False)),
    "recording_min": round(t[-1] / 60, 1),
    "lost_packets": int(data_gaps.missing_packets.sum()) if len(data_gaps) else 0,
    "baseline_s": round(float(baseline.duration_s), 1),
    "baseline_rotation_median": round(float(baseline.rotation_median_deg_s), 2),
    "assembly_rotation_median": round(float(assemblies.rotation_median_deg_s.median()), 2),
    "baseline_still": bool(still),
    "gap_before_process_min": round(float(assemblies.pause_before_s.iloc[0]) / 60, 1),
    "process_min": round((PROCESS_END - PROCESS_START) / 60, 1),
    "n_assemblies": int(len(assemblies)),
    "assembly_median_s": round(float(assemblies.duration_s.median()), 1),
    "marker_problems": int(len(marker_log)),
    "tags_within_5s": finite(np.mean(lag < 5)),
    "clock_difference_s": finite(clock_difference),
    "wristband_minus_eeg_s": round(float(clock_offset + start_us / 1e6), 3),
    "long_unmarked_gaps_min": [round(g / 60, 1) for g in long_gaps.pause_before_s],
    "blink_process_pct": round(float(blink[in_process].mean() * 100), 1),
    "pct_time_code3_or_4": {c: round(float(quality_time.loc[c, [k for k in quality_time.columns if k.startswith(("3", "4"))]].sum()), 1) for c in channels},
    "retained_process_pct": {c: round(float(v), 1) for c, v in retained.items()},
    "lost_non_blink_pct": {c: float(v) for c, v in lost.items()},
    "clean_baseline_epochs": dict(zip(channels, map(int, n_clean_base))),
    "roi_all_clean_pct": {k: round(float(v), 1) for k, v in roi_retained.loc["all electrodes clean %"].items()},
    "roi_any_clean_pct": {k: round(float(v), 1) for k, v in roi_retained.loc["at least one electrode clean %"].items()},
    "band_change_from_baseline_pct": {b: {c: finite(v) for c, v in channel_view[b].items()} for b in channel_view.columns},
    "usable_electrodes": [c for c in ANALYSIS_ELECTRODES if usable[c]],
    "valid_assemblies": {n: int(summary[n].notna().sum()) for n in INDICATORS},
    "blink_baseline_pct": round(float(blink[in_baseline].mean() * 100), 1),
    "theta_blink_ratio": {k: finite(v) for k, v in theta_blink_ratio.items()},
    "posterior_beta_change_pct": finite(posterior_beta),
    "posterior_beta_change_pct_strict_muscle": finite(posterior_beta_strict),
    "fatigue_rho_by_region": {k: finite(v) for k, v in fatigue_region_rho.items()},
    "beta_muscle_rho": finite(beta_muscle_rho),
    "trend_rho": {label: dict(zip(INDICATORS, map(finite, vals))) for label, vals in trend.items()},
    "duration_rho": finite(duration_rho),
    "code2_pct": {c: round(float(quality_time.loc[c, "2 fair"]), 1) for c in channels},
    "retained_process_pct_code1_only": {c: round(float(v), 1) for c, v in zip(channels, (~code1_only[in_process]).mean(0) * 100)},
    "process_level": {label: dict(zip(INDICATORS, map(finite, level[label]))) for label in level.columns},
    "duration_indicator_rho": dict(zip(INDICATORS, map(finite, duration_link.iloc[:, 0]))),
    "duration_indicator_partial_rho": dict(zip(INDICATORS, map(finite, duration_link.iloc[:, 1]))),
    "duration_indicator_partial_rho_blinks_kept": dict(zip(INDICATORS, map(finite, duration_link.iloc[:, 2]))),
    "duration_indicator_rho_strict_muscle": dict(zip(INDICATORS, map(finite, duration_link.iloc[:, 3]))),
    "duration_indicator_partial_rho_strict_muscle": dict(zip(INDICATORS, map(finite, duration_link.iloc[:, 4]))),
    "parietal_components": {k: {a: finite(b) for a, b in v.items()} for k, v in components.items()},
    "rotation_rho": finite(rotation_rho),
}
(out_dir / f"summary_{participant_id}.json").write_text(json.dumps(participant_summary, indent=2))
per_assembly_table = summary.copy()
for label, suffix, t in [("log power", " [log dB]", indicators_log), ("relative power", " [rel]", indicators_rel)]:
    alt = per_assembly({n + suffix: t[n].to_numpy() for n in INDICATORS})
    per_assembly_table = per_assembly_table.join(alt)
per_assembly_table.insert(0, "participant", participant_id)
per_assembly_table.insert(1, "start_s", assemblies["start_s"].to_numpy().round(2))
per_assembly_table.insert(2, "end_s", assemblies["end_s"].to_numpy().round(2))
per_assembly_table.to_csv(out_dir / f"assemblies_{participant_id}.csv")
marker_log.to_csv(out_dir / f"markers_{participant_id}.csv", index=False)
band_means.to_csv(out_dir / f"bands_{participant_id}.csv")
print(f"Saved in outputs/: summary_{participant_id}.json, and assemblies_, bands_ and markers_{participant_id}.csv")
''')

# Usage: build_notebook.py OUT.ipynb PARTICIPANT DATA_DIR CORRECTED_TAGS_FILE [EXTRA_DATA_DIR ...]   (paths relative to DATA_ROOT)
PARTICIPANT, DATA_PATH, TAGS_PATH, EXTRA = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
for c in cells:
    c["source"] = (c["source"].replace("{PARTICIPANT}", PARTICIPANT).replace("{DATA_DIR}", DATA_PATH)
                   .replace("{TAGS_FILE}", TAGS_PATH).replace("{EXTRA_DIRS}", json.dumps(EXTRA)))
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1], len(cells), "cells")
