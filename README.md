# EEG 101 Sleep

![Night 5 paired sleep EEG. A real spindle excerpt shows PSG F4–C4 and the NeuraDock half-difference on a shared time axis with independent amplitude scales.](docs/assets/night5-course-banner.png)

Follow one night of two-channel NeuraDock EEG and simultaneous polysomnography (PSG) from the waveform to whole-night staging and sleep microstructure.

**[See the findings first →](lesson04_epoch_comparison/README.md)** · **[Run the notebooks in VS Code →](#run-the-notebooks-in-vs-code)**

## Night 5 at a glance

Across **957 thirty-second epochs**, the device's automatic five-stage labels agreed with the PSG report in **75.1%** of epochs (719/957). After epoch-by-epoch review, agreement was **85.8%** (821/957). [Lesson 4](lesson04_epoch_comparison/README.md) explains the comparison and lets you inspect the mismatches in an interactive report that runs offline without Python.

The PSG reference is a rule-based report with one documented manual adjustment. Night 5 was a single paired recording with no independent technologist scoring.

## Four lessons, one recording

| Lesson | What you'll do | Start here |
| --- | --- | --- |
| **01 · Read real sleep signals** | Compare aligned traces. Find slow waves, spindles, and a K-complex candidate. | [Notebook](lesson01_reading_sleep_eeg/Lesson01_Reading_Sleep_EEG.ipynb) · [Guide](lesson01_reading_sleep_eeg/README.md) |
| **02 · Score a full night** | Run a random forest and YASA ×5. Compare their epoch predictions with the PSG report. | [Notebook](lesson02_sleep_staging/Lesson02_Sleep_Staging.ipynb) · [Guide](lesson02_sleep_staging/README.md) |
| **03 · Measure sleep microstructure** | After signal-quality checks, measure slow-wave activity, spindle candidates, phase coupling, and sleep continuity. | [Notebook](lesson03_sleep_microstructure/notebooks/NeuraDock_Brain_Aging_Cognitive_Health.ipynb) · [Guide](lesson03_sleep_microstructure/README.md) |
| **04 · Explore the whole-night comparison** | Jump from the confusion matrix to aligned waveforms at any 30-second epoch. | [Key findings](lesson04_epoch_comparison/README.md) · [Interactive report](lesson04_epoch_comparison/Night5_Epoch_Comparison.html) |

Lesson 2 runs separate models and applies its own primary analysis mask. Its results use a different comparison protocol from the Lesson 4 report.

## Run the notebooks in VS Code

On GitHub, choose **Code → Download ZIP** and extract the full folder, or clone this repository. Install [Python 3.12](https://www.python.org/downloads/) and [VS Code](https://code.visualstudio.com/) with the Microsoft **Python** and **Jupyter** extensions. The first dependency installation needs internet access. With the included data, all four lessons then run offline.

**Windows.** Double-click [Open-Course.cmd](Open-Course.cmd) in File Explorer. It sets up the shared `.venv` and opens Lesson 1 in the VS Code desktop app. To set up the environment manually, run these commands in the course folder in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS and Linux.** Open the course folder in VS Code and run these commands in its terminal.

```sh
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

Open a notebook. If VS Code shows **Restricted Mode**, review the files before trusting the workspace. In the notebook, choose **Select Kernel → Python Environments → `.venv`**. If prompted, choose **Select Another Kernel** first. Press **Shift+Enter** to step through cells or use **Run All**. [VS Code kernel selection guide](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)

**Interactive report.** In the downloaded folder, open [Night5_Epoch_Comparison.html](lesson04_epoch_comparison/Night5_Epoch_Comparison.html) in a current browser. On Windows, [Open-Comparison.cmd](lesson04_epoch_comparison/Open-Comparison.cmd) opens it in Edge or Chrome.

## Data and reuse

The paired Night 5 exports contain NeuraDock at 250 Hz and relevant PSG channels at 200 Hz. Lesson 1 uses aligned excerpts at their native rates, as in the banner. Lessons 2 and 3 use 100 Hz aligned replays. Lesson 4 embeds display waveforms and epoch comparisons in the HTML. The original acquisition files and EDF participant headers are outside the package.

Code is distributed under the [MIT license](LICENSE). Participant recordings, excerpts, and course text have separate permissions.
