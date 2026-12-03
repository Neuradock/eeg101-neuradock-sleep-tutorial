# Night 5 data inventory

The report spans 957 consecutive 30-second epochs, or 7 hours 58 minutes 30 seconds, from the simultaneous NeuraDock and PSG recordings used across the course. All lesson times are relative to the report start. The runnable replay and data tables are bundled. [Replay manifest and hashes](data/replay_manifest.json)

| Bundled file | Contents |
| --- | --- |
| `data/aligned_night05.npz` | Three aligned 100 Hz signals and the separate native 200 Hz PSG C4–A1 signal with epoch start indices. |
| `data/epochs.csv` | Report stages, one manually adjusted stage flag, and channel-specific quality indicators. |
| `data/replay_manifest.json` | Original file hashes, alignment, units, source channel order, and replay integrity checks. |

The original paired files were a continuous 16-bit PSG EDF, a legacy NeuraDock 47-field text export, and the HTML comparison report. The EDF contained 17 signals across 34,871 seconds. The replay uses the physical calibration for C4–A1 and F4–A1. The two verified NeuraDock export columns, `raw0` and `raw1`, have five samples per packet and a nominal 250 Hz sample clock. The analysis uses their half-difference `(raw0 - raw1) / 2` in export units, with no independent gain or electrode-placement calibration. The default analysis uses a 100 Hz shared grid with a 40 Hz antialiasing cutoff. The separate high-frequency demonstration uses the native C4–A1 at 200 Hz.

NeuraDock integrity checks evaluate packet continuity, nonfinite values, flat runs of at least 0.5 seconds, and a 250 ms packet-clock residual range. The replay includes 699 integrity-eligible NeuraDock epochs. Of the other 258, 255 have a packet counter discontinuity across the extraction interval and its filter margin, two contain a flat run, and one has incomplete coverage. The report flags 109 epochs for poor quality on both NeuraDock channels and 224 for one channel, with overlap possible. The configurable analysis screens these masks before computing features.

The PSG report contains 423 W, 63 N1, 273 N2, 147 N3, and 51 R epochs. A technician-scored full-night reference was unavailable. The report flags reference noise on 667 epochs, including all 51 labeled R. The default PSG screen excludes these alongside clipped or flat epochs on each derivation. Inspect the generated `quality_report.json` for eligible durations by signal and stage.

The recording has no stimulus markers, repeated nights, clinical cognitive assessment, imaging, or fluid biomarkers. All waveforms and labels are from one paired recording. The methods reproduce within-recording observations and candidate detections.
