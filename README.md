# EEG, skin conductance and pulse during a repetitive collaborative assembly

Code of the Master's thesis *Analysis of neurophysiological signals for cognitive state assessment in industrial tasks*
(Politecnico di Torino, supervisor Prof. Riccardo Gervasi). It processes the EEG and the wristband signals (skin
conductance, EDA; pulse, PPG) of 38 participants who repeatedly assembled a diaphragm water pump with a collaborative robot.

No raw data are stored here. The recordings stay in the shared project folder, are read in place and are never modified.

## Contents

| Path | What it is |
|---|---|
| `01_eeg_exploration_and_preprocessing.ipynb` | First exploration of one recording |
| `2026-12-10_eeg_notebooks/` | EEG notebooks of four participants, version of 10 December 2026 (older than the scripts) |
| `2026-12-24_eeg_eda_ppg_code/` | The analysis scripts for EEG, EDA and PPG, listed below |
| `Four participants/`, `Participants 05-38/` | One executed notebook per participant, and `outputs/` with its results |
| `group_results/` | Group tables, standard plots of all participants, and every number quoted in the thesis (`report_numbers.txt` for the EEG, `wristband_numbers.txt` for the wristband and the comparison of the signals) |

Scripts in `2026-12-24_eeg_eda_ppg_code/`:

| File | What it does |
|---|---|
| `build_notebook.py` | Template of the participant notebooks: every processing step, with its justification |
| `participants.json` | EEG export and corrected tags used for each participant |
| `rerun_all.py` | Rebuilds and runs the notebooks |
| `group_analysis.py` | Group tables and figures, including those of the thesis |
| `overview.py` | One line per participant (`overview_participants.csv`) |
| `wristband.py` | Skin conductance, heart rate, RMSSD and hand motion of every participant, on the same segments as the EEG |
| `wristband_known_truth.py` | Test of heart rate and RMSSD on signals whose true values are known; sets the quality limit of RMSSD |
| `wristband_group.py` | Group statistics of the wristband, relation with the EEG, comparison of the signals; thesis tables and figures |
| `wristband_check.py` | Second, independent implementation, from the raw `.avro` files; compares its results with the saved ones |

## How to run

1. Install Python 3.9 or later with NumPy, pandas, SciPy, Matplotlib, openpyxl, Jupyter and nbconvert.
2. Write the path of the shared project folder (the one with `Database_EEG` and `Database Empatica EDA PPG`) in a text file
   named `data_root.txt` next to this README, or in the environment variable `EEG_DATA_ROOT`.
3. EEG: in the folder `2026-12-24_eeg_eda_ppg_code`, run `python3 rerun_all.py` (about 6 minutes), then `python3 group_analysis.py`
   and `python3 overview.py`.
4. Wristband, after the EEG (about 1.5 minutes in all): run `wristband.py`, `wristband_known_truth.py`, `wristband_group.py` and
   `wristband_check.py` in this order. The last one must end with `ALL CHECKS PASSED`. If the shared folder is on OneDrive, make
   its files available offline first.

## Processing steps: EEG

1. **Segments.** The role of every segment comes from the corrected wristband tags (`tags_corretti.csv`), its times from the
   EEG markers, or from the tag when the marker is missing. Every difference is listed in the marker log of the notebook and
   in `group_results/marker_report.csv`. The interval between baseline and first assembly was training and is excluded.
   The labels in `tags2.csv` are shifted in 19 participants, so that file is not used.
2. **Filter.** 1-45 Hz Butterworth, zero phase, and 50 Hz notch.
3. **Artifacts.** 2-s epochs, excluded per electrode by device quality (codes 3 and 4), saturation, amplitude, jumps, blinks
   (prefrontal and frontal electrodes) and muscle activity. The limits come from the participant's own resting baseline.
4. **Indicators.** Frontal theta, parietal and occipital alpha, theta/alpha ratio, engagement index and fatigue index,
   normalised to the baseline as in Balconi et al. (2026).
5. **Trends.** Spearman correlation of each indicator with the assembly number and with the assembly duration.
6. **Checks.** Code 2 excluded, stricter muscle limit, blinks kept or excluded everywhere, no cleaning, log power, relative power.

Criteria for missing data, the same for everyone: an electrode needs 60 s of clean baseline and 10% of the process; an assembly
mean needs 20 s of clean data; a trend needs valid means in half of the assemblies.

## Processing steps: wristband (Empatica EmbracePlus)

1. **Segments.** Those of the EEG, moved to the clock of the wristband with `wristband_minus_eeg_s` (`summary_<ID>.json`).
2. **Skin conductance (4 Hz).** Low-pass filter at 0.35 Hz. Samples are excluded if they are outside 0.05-60 µS, change faster than
   10 µS/s or by more than 20% within 2 s, or if the skin temperature is outside 25-40 °C, with a margin of 5 s. Level: median of the
   valid samples. Responses: rises of at least 0.05 µS within 5 s.
3. **Pulse (64 Hz).** The systolic peaks are the *minima* of the exported signal. Band-pass 0.67-8 Hz, multi-scale peak detection, and
   10-s windows accepted by heart rate, beat intervals and similarity of the pulses (r >= 0.86 for heart rate, r >= 0.98 for RMSSD).
4. **Hand motion.** Standard deviation of the acceleration in the same windows; the hand is still below 0.05 g.
5. **Checks.** First and second half of the assemblies, 30 minutes of wear, hand motion and skin temperature removed, quiet or still
   windows only, other filters and limits, beats of the device, delay between hand motion and skin conductance.

Criteria for missing data, the same for everyone: 60 s of clean baseline for the level relative to rest; 10% of the process; 30 s of
clean data for the value of an assembly; valid values in half of the assemblies for a trend.

Known limits: the electrodes had not settled at the wrist when the baseline was recorded, so the increase of skin conductance is not
evidence of arousal; RMSSD cannot be measured during the assemblies because of the hand motion; P12 and P07 have no usable skin
conductance.
