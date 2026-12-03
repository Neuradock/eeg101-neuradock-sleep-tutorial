# Lesson 2 · From a 30-second waveform to an overnight hypnogram

Compare a random forest and YASA ×5 on 30-second epochs from Night 5. Follow the results from the overnight hypnogram to confusion matrices and four guided waveform cases. Use the NeuraDock half-difference for inference and the paired PSG report to investigate model disagreements.

## Run the lesson

Follow the [shared Python 3.12 setup](../README.md), open [Lesson02_Sleep_Staging.ipynb](Lesson02_Sleep_Staging.ipynb) and run all cells. The first inference cell runs both models and creates the figures and results. After a successful run, set `recompute = False` to reuse those results. Allow about an hour for the exercises.

You can also generate the results from the repository root using the shared environment.

- **Windows PowerShell** `.\.venv\Scripts\python.exe lesson02_sleep_staging/scripts/run_gain5.py`
- **macOS or Linux** `./.venv/bin/python lesson02_sleep_staging/scripts/run_gain5.py`

Open `Lesson02_Results.html` after generation for a browser view. Look in `outputs/gain5/` for the predictions, summary, per-stage metrics, confusion matrices and waveform figures.

## What the models see

- The recorded raw0 and raw1 channels are combined as `(raw0 - raw1) / 2`, then aligned to the report at 100 Hz. The original NeuraDock samples were 250 Hz. The paired PSG waveform samples were 200 Hz and the course uses a common grid for plotting.
- The random forest uses five relative band-power features at the original export scale. The [training manifest](models/rf_training.json) documents the public Sleep-EDF training and held-out participants. No public recording is required to run this lesson.
- YASA uses its pretrained single-channel EEG LightGBM and receives the device half-difference scaled by five in nominal microvolts. It uses surrounding epochs in the same overnight input. The multiplier is a replay setting from a gain sweep on this night.
- The [base replay](data/data_manifest.json) covers 699 original device windows. For 16 more, the archive uses continuous samples, and for 242 it resamples the available samples to fill a 30-second grid. This alters time intervals near gaps and can affect spectral or waveform measurements. The actual processing method and quality flags remain attached to the predictions.

Both models predict all 957 stages. The primary comparison covers 896 epochs after excluding 61 instances where central PSG EEG reached a digital rail. RF matched the existing PSG report in 529 epochs (59.0%) and YASA ×5 in 693 (77.3%). The PSG report contains rule-based stages with one manually adjusted epoch. These are agreement measurements against that report for one recording.

The archived guided PSG windows preserve the aligned, EDF-calibrated signal used in the original figures and include one second of padding on each side. The [case metadata](data/gain5_cases.json) records their source hash and teaching observations. Times in the course are relative to the report. Code and plots have no dependency on the original EDF header or proprietary recording paths.
