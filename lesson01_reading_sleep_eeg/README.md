# Lesson 1 · Reading real sleep EEG

Use paired NeuraDock and polysomnography (PSG) excerpts to identify a slow wave, a sleep spindle, and a K-complex candidate. A fourth excerpt is an independent exercise. Allow about 45 minutes.

Follow the [repository setup](../README.md), open [the notebook](Lesson01_Reading_Sleep_EEG.ipynb), select the shared Python environment, and choose **Run All**. The notebook displays static figures and interactive Plotly charts. It also writes browser-ready HTML and PNG files to `outputs/`. Keep `plotly.min.js` alongside the HTML files for offline viewing.

| Excerpt | Report epoch (zero-based) | Focus |
| --- | --- | --- |
| Slow wave | 289 | Slow cycles and corresponding activity |
| Spindle | 246 | A brief oscillation train with an optional 11–16 Hz view |
| K-complex candidate | 248 | Biphasic shape and the corresponding deflection |
| Practice | 247 | Identify the feature and point to evidence |

The [case manifest](data/cases.json) documents the selected 90-second windows, timing map, filter settings, integrity checks, and source hashes. The included samples preserve native rates of 200 Hz for PSG and 250 Hz for NeuraDock. CH1 and CH2 correspond to the first two export columns, and the report's C signal is their half-difference. The shared time axis follows the existing report. Exact NeuraDock electrode positions, physical reference, and cross-device gain calibration remain unverified.

The report provides candidate locations, and the examples were selected by visual morphology. Independent technician staging and expert event labels were unavailable for this recording. The excerpts support within-recording waveform observations.
