# Lesson 4 · One-click device vs. PSG comparison

Explore the Night 5 NeuraDock and polysomnography (PSG) comparison across **957 consecutive 30-second epochs** (7 h 58 min 30 s).

## Key findings

| Device scores compared with the PSG report | Five-stage agreement | Cohen's κ |
| --- | ---: | ---: |
| Automatic (algorithm v2.3.2) | **75.1%** (719 / 957) | 0.65 |
| After epoch-by-epoch review | **85.8%** (821 / 957) | 0.80 |

Of the **152** device epochs that changed during review, **119** gained agreement with the PSG report, **17** lost agreement, and **16** still differed. The report compares scores from one night using rule-based PSG labels. No independent technologist scored this night.

The headline automatic comparison counts one signal-dropout epoch as a mismatch. The five-stage confusion matrix omits that epoch because it has no device stage.

## Open and explore

On Windows, double-click [Open-Comparison.cmd](Open-Comparison.cmd) in File Explorer to open the report in Edge or Chrome. On any platform, open [Night5_Epoch_Comparison.html](Night5_Epoch_Comparison.html) from your downloaded course folder in a current browser. The HTML contains the data it needs and runs offline. In VS Code, open this README and press `Ctrl+Shift+V` on Windows/Linux or `Cmd+Shift+V` on macOS to preview the findings.

1. Use **Open reviewed comparison** to see the whole-night hypnograms and confusion matrix. Rows are PSG stages and columns are device stages.
2. Use **Inspect an automatic REM mismatch** to jump to an epoch scored REM by PSG and N2 by the device. This pairing appeared in 29 of the 51 PSG REM epochs with automatic scoring and in 3 after review. Read the signal-quality notes and compare the aligned waveforms and spectrograms.
3. Click an off-diagonal cell in the confusion matrix to filter a stage pair. Use **Mismatch ▶** to step through it. Switch between automatic and reviewed scores to see how the comparison changes.

This lesson uses the comparison already embedded in the supplied Night 5 report. Lesson 2 runs a separate model comparison with random forest and YASA ×5 and applies its own primary analysis mask.
