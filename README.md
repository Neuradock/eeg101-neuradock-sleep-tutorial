# EEG 101 Sleep

![Night 5 paired sleep EEG. A real spindle excerpt shows PSG F4–C4 and the NeuraDock half-difference on a shared time axis with independent amplitude scales.](docs/assets/night5-course-banner.png)

Follow one night of two-channel NeuraDock EEG and simultaneous polysomnography (PSG) from the waveform to whole-night staging and sleep microstructure.

**[Watch the course video →](#course-video)** · **[See the findings first →](lesson04_epoch_comparison/README.md)** · **[Run the notebooks in VS Code →](#run-the-notebooks-in-vs-code)**

## Course video

**A Night in Signals** is a 60-second look at Night 5, from whole-night staging to a K-complex candidate and fast-spindle coupling.

[![Night 5 video poster with EEG traces and agreement with the PSG report of 75.1% for automatic labels and 85.8% after review.](docs/assets/night5-video-poster.jpg)][night5-video]

[Download the 1080p MP4][night5-video]

[night5-video]: https://github.com/Neuradock/eeg101-neuradock-sleep-tutorial/releases/download/course-video-v1/EEG101-Sleep-Night5-60s.mp4

## Night 5 at a glance

Across **957 thirty-second epochs**, the device's automatic five-stage labels agreed with the PSG report in **75.1%** of epochs (719/957). After epoch-by-epoch review, agreement was **85.8%** (821/957). [Lesson 4](lesson04_epoch_comparison/README.md) explains the comparison and lets you inspect the mismatches in an interactive report that runs offline without Python.

The PSG reference is a rule-based report with one documented manual adjustment. Night 5 was a single paired recording with no independent technologist scoring.

## See what you will learn

See results from the notebooks and a comparison drawn from Night 5 report data. Select an image to open its lesson.

| | |
| --- | --- |
| **01 · Read real sleep signals**<br>[![Aligned PSG F4–C4 and NeuraDock EEG traces around a K-complex candidate.](docs/assets/preview-01-signals.png)](lesson01_reading_sleep_eeg/Lesson01_Reading_Sleep_EEG.ipynb)<br>Find slow waves, spindles, and a K-complex candidate in aligned traces.<br>[Notebook](lesson01_reading_sleep_eeg/Lesson01_Reading_Sleep_EEG.ipynb) · [Guide](lesson01_reading_sleep_eeg/README.md) | **02 · Score a full night**<br>[![Whole-night hypnograms for PSG report labels, random forest, and YASA ×5.](docs/assets/preview-02-staging.png)](lesson02_sleep_staging/Lesson02_Sleep_Staging.ipynb)<br>Compare model predictions across the night using the PSG report.<br>[Notebook](lesson02_sleep_staging/Lesson02_Sleep_Staging.ipynb) · [Guide](lesson02_sleep_staging/README.md) |
| **03 · Measure sleep microstructure**<br>[![Slow and fast spindle candidate rates for the NeuraDock, PSG C4, and PSG F4 traces.](docs/assets/preview-03-microstructure.png)](lesson03_sleep_microstructure/notebooks/NeuraDock_Brain_Aging_Cognitive_Health.ipynb)<br>Check signal quality, then measure slow waves, spindle candidates, phase coupling, and sleep continuity.<br>[Notebook](lesson03_sleep_microstructure/notebooks/NeuraDock_Brain_Aging_Cognitive_Health.ipynb) · [Guide](lesson03_sleep_microstructure/README.md) | **04 · Explore the whole-night comparison**<br>[![Confusion matrices comparing automatic and reviewed NeuraDock labels with the five-stage PSG report.](docs/assets/preview-04-comparison.png)](lesson04_epoch_comparison/README.md)<br>Jump from the confusion matrix to aligned waveforms at any 30-second epoch.<br>[Key findings](lesson04_epoch_comparison/README.md) · [Interactive report](lesson04_epoch_comparison/Night5_Epoch_Comparison.html) |

Lesson 2 evaluates two models under its own primary analysis mask. Lesson 4 reports the whole-night comparison, including the device's automatic and reviewed labels.

## Course roadmap

![Course roadmap from paired EEG waveforms through whole-night staging and sleep microstructure to the Night 5 report and the Sleep Staging Agent application direction.](docs/assets/sleep-course-roadmap.png)

A **Sleep Staging Agent** is one application of this workflow. **Lesson 4** provides the local, interactive Night 5 comparison report.

## Run the notebooks in VS Code

On GitHub, choose **Code → Download ZIP** and extract the full folder, or clone this repository. Install [64-bit Python 3.12](https://www.python.org/downloads/) and [VS Code](https://code.visualstudio.com/) with the Microsoft **Python** and **Jupyter** extensions. The first dependency installation needs internet access. With the included data, all four lessons then run offline.

**Windows.** Use x64 Python 3.12. Double-click [Open-Course.cmd](Open-Course.cmd) in File Explorer. It sets up the shared `.venv` and opens Lesson 1 in the VS Code desktop app. To set up the environment manually, run these commands in the course folder in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `py -3.12` is unavailable, check that `python --version` returns `Python 3.12.x`, then use `python -m venv .venv`. Lesson 2 uses LightGBM, which requires the [Microsoft Visual C++ runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170) on Windows systems without it.

**macOS and Linux.** Open the course folder in VS Code and run these commands in its terminal.

```sh
python3.12 -m venv .venv
./.venv/bin/python -m pip install --prefer-binary -r requirements.txt
```

On macOS, install the OpenMP runtime required by LightGBM, for example with `brew install libomp`. [LightGBM installation notes](https://pypi.org/project/lightgbm/4.7.0/#install-from-pypi)

Open a notebook. If VS Code shows **Restricted Mode**, review the files before trusting the workspace. In the notebook, choose **Select Kernel → Python Environments → `.venv`**. If prompted, choose **Select Another Kernel** first. Press **Shift+Enter** to step through cells or use **Run All**. [VS Code kernel selection guide](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)

**Interactive report.** In the downloaded folder, open [Night5_Epoch_Comparison.html](lesson04_epoch_comparison/Night5_Epoch_Comparison.html) in a current browser. On Windows, [Open-Comparison.cmd](lesson04_epoch_comparison/Open-Comparison.cmd) opens it in Edge or Chrome.

## Related course

The public [NeuraDock EEG 101 companion course](https://github.com/Neuradock/neuradock-eeg-101#readme) takes five lessons to build an EEG workflow. It starts with signal formation, then covers reading recordings, checking signal quality, and measuring Alpha power. The final lesson guides a supervised live Alpha observation using a connected NeuraDock device and the separately installed NeuraDock Agent.

## Data and reuse

The paired Night 5 exports contain NeuraDock at 250 Hz and relevant PSG channels at 200 Hz. Lesson 1 uses aligned excerpts at their native rates, as in the banner. Lessons 2 and 3 use 100 Hz aligned replays. Lesson 4 embeds display waveforms and epoch comparisons in the HTML. The original acquisition files and EDF participant headers are outside the package.

Code is distributed under the [MIT license](LICENSE). Participant recordings, excerpts, and course text have separate permissions.
