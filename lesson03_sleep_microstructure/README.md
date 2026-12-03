# Lesson 3 · Sleep EEG, Brain Aging, and Cognitive Health

Use the same Night 5 NeuraDock and polysomnography (PSG) recording as Lessons 1 and 2 to study sleep microstructure. Allow 90–110 minutes. After applying quality control, you will measure slow-wave activity, spindle and K-complex candidates, phase–amplitude coupling, modulation spectra, aperiodic spectra, and sleep continuity.

## Run the lesson

1. Follow the [repository setup](../README.md) and select the shared Python 3.12 kernel.
2. Open [the notebook](notebooks/NeuraDock_Brain_Aging_Cognitive_Health.ipynb), then select **Run All Cells**.
3. Open `outputs/report/report.html` inside this lesson's folder to review the figures and evidence table. The neighboring `feature_summary.csv` and `quality_report.json` explain the eligible recording time and the status of each measurement.

You can reproduce the same analysis from the repository root using the shared environment.

- **Windows PowerShell** `.\.venv\Scripts\python.exe lesson03_sleep_microstructure/run_course.py`
- **macOS or Linux** `./.venv/bin/python lesson03_sleep_microstructure/run_course.py`

Use `--output PATH` on the command line or the `LESSON03_OUTPUT` environment variable for the notebook to write results to a different directory. The bundled replay includes the native 200 Hz PSG C4 signal used in the 30–45 Hz demonstration. All analysis runs offline after dependencies are installed.

## What to look for

- The report covers 957 epochs of 30 seconds each. NeuraDock passes the integrity checks on 699 epochs. The full default quality screen retains 539 NeuraDock epochs, including 131.0 minutes of N2/N3.
- The NeuraDock primary sigma coupling result gives a within-run shift-test p-value of 0.11. The notebook shows the phase distribution and surrogate comparison together.
- The three derivations lack 500 seconds of continuous eligible N2 for the primary infraslow analysis. The figure shows the NREM analyses and explains the shorter-window sensitivity check.
- The NeuraDock Process S fit has a wide interval for its time constant. Check the usable bins and residuals before interpreting the point estimate.

## Reference labels and measurements

The PSG report used rule-based sleep stages, with one manually adjusted window. An independent technician-scored full-night hypnogram was unavailable. Each derivation has its own quality mask. The NeuraDock half-difference retains its original export units, while PSG amplitudes use the EDF physical calibration. The recording supports a single-night methods exercise. Clinical or mechanistic conclusions require independent measurements and additional recordings. [Data inventory](data_inventory.md) · [Literature matrix](references/literature_matrix.csv)

## Optional replay rebuild

Maintainers who already have access to the original paired EDF, NeuraDock legacy text export, and comparison report can run the existing extraction code. Keep those files local. From this lesson's folder, provide the input paths explicitly and use a copy of the configuration with alternate `replay`, `epochs`, and `manifest` paths so the included replay stays intact.

- **Windows PowerShell** `..\.venv\Scripts\python.exe -m src.io_adapters --config PATH_TO_LOCAL_CONFIG --edf PATH_TO_PSG_EDF --nd PATH_TO_ND_EXPORT --report PATH_TO_COMPARISON_REPORT`
- **macOS or Linux** `../.venv/bin/python -m src.io_adapters --config PATH_TO_LOCAL_CONFIG --edf PATH_TO_PSG_EDF --nd PATH_TO_ND_EXPORT --report PATH_TO_COMPARISON_REPORT`
