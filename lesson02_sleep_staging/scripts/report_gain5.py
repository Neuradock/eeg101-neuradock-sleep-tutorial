"""Build the local Lesson 2 page from the whole-night five-stage comparison."""
from __future__ import annotations

import json
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

import pandas as pd



STAGES = ('W', 'N1', 'N2', 'N3', 'R')
MODELS = {'rf': 'Random forest', 'yasa': 'YASA ×5'}


def percent(value):
    return f'{value:.1%}' if pd.notna(value) else '—'


def table(headers, rows):
    labels = ''.join(f'<th scope="col">{escape(str(value))}</th>' for value in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(str(value))}</td>' for value in row) + '</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{labels}</tr></thead><tbody>{body}</tbody></table></div>'


def make_gain5_report(outputs: Path, page: Path) -> None:
    lesson = page.parent

    def href(path: Path) -> str:
        relative = Path(os.path.relpath(path.resolve(), lesson.resolve())).as_posix()
        return quote(relative, safe='/')

    summary = pd.read_csv(outputs / 'summary.csv').set_index(['split', 'model'])
    detail = pd.read_csv(outputs / 'per_stage.csv').set_index(['split', 'model', 'stage'])
    predictions = pd.read_csv(outputs / 'predictions.csv', usecols=['psg_ref', 'psg_ref_noise', 'rf', 'yasa'])
    metadata = json.loads((outputs / 'metadata.json').read_text(encoding='utf-8'))
    total = len(predictions)
    common = int(summary.loc[('common', 'rf'), 'n_compared'])
    recovery = metadata['recovery_counts']
    reused = int(recovery['original_replay_unchanged'])
    contiguous = int(recovery['continuous_clock_grid'])
    resampled = int(recovery['observed_samples_rescaled_to_30s'])

    overall_rows = []
    for model, label in MODELS.items():
        row = summary.loc[('common', model)]
        overall_rows.append([
            label, f'{predictions[model].notna().sum()} / {total}',
            f'{int(row.matched)} / {common} ({percent(row.accuracy)})',
            percent(row.balanced_accuracy), percent(row.macro_f1), f'{row.kappa:.3f}',
        ])
    overall_table = table(['Model', 'Overnight coverage', 'Primary agreement', 'Balanced accuracy', 'Macro F1', 'Cohen κ'], overall_rows)

    stage_rows = []
    for stage in STAGES:
        rf = detail.loc[('common', 'rf', stage)]
        yasa = detail.loc[('common', 'yasa', stage)]
        stage_rows.append([
            stage, int(rf.support), f'{int(rf.tp)} ({percent(rf.recall)})', percent(rf.precision),
            f'{int(yasa.tp)} ({percent(yasa.recall)})', percent(yasa.precision),
        ])
    stage_table = table(['PSG report stage', 'Reference epochs', 'RF matches (recall)', 'RF precision',
                         'YASA ×5 matches (recall)', 'YASA ×5 precision'], stage_rows)

    matrix = pd.read_csv(outputs / 'yasa_confusion.csv', index_col=0)
    n1_matches = int(matrix.loc['N1', 'N1'])
    n1_total = int(matrix.loc['N1'].sum())
    n3_matches = int(matrix.loc['N3', 'N3'])
    n3_total = int(matrix.loc['N3'].sum())
    n3_to_n2 = int(matrix.loc['N3', 'N2'])
    wake_to_r = int(matrix.loc['W', 'R'])
    report_r = predictions['psg_ref'].eq('R')
    r_reference_noise = int((report_r & predictions['psg_ref_noise'].eq(1)).sum())

    all_rows = []
    for model, label in MODELS.items():
        row = summary.loc[('all_report_labels', model)]
        all_rows.append([label, f'{int(row.matched)} / {int(row.n_compared)}',
                         percent(row.accuracy), percent(row.macro_f1)])
    all_table = table(['Model', 'Matches / reported epochs', 'Agreement', 'Macro F1'], all_rows)

    cases_path = lesson / 'data' / 'gain5_cases.json'
    cases = json.loads(cases_path.read_text(encoding='utf-8'))['cases'] if cases_path.is_file() else []
    case_blocks = []
    for case in cases:
        title = escape(case['title'])
        epoch = int(case['epoch_id'])
        observations = ''.join(f'<li>{escape(item)}</li>' for item in case['observations'])
        plot = href(lesson / case['plot'])
        psg, rf, yasa = (escape(case[key]) for key in ('psg', 'rf', 'yasa_x5'))
        case_blocks.append(f'''
<article>
  <h3>Epoch {epoch} · {title}</h3>
  <p class="labels">PSG report <strong>{psg}</strong> · Random forest <strong>{rf}</strong> · YASA ×5 <strong>{yasa}</strong></p>
  <figure><img loading="lazy" src="{plot}" alt="Aligned waveforms for epoch {epoch}"></figure>
  <ul>{observations}</ul>
</article>''')
    case_section = ''.join(case_blocks)

    html = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lesson 2 | Night 5 staging results</title>
<style>
  :root {{ color-scheme: light; font-family: system-ui, sans-serif; color: #1c2f36; background: #f3f4ee; }}
  body {{ margin: 0; }} main {{ max-width: 1000px; margin: auto; padding: clamp(18px, 5vw, 60px); }}
  header {{ padding: 20px 0 26px; border-bottom: 1px solid #d4ded7; }}
  header p:first-child {{ color: #226350; font-weight: 700; }}
  h1 {{ font-size: clamp(32px, 6vw, 58px); line-height: 1.15; margin: .25em 0; }}
  h2 {{ margin-top: 1.8em; line-height: 1.25; }} h3 {{ margin-bottom: .25em; }}
  p, li {{ line-height: 1.7; }} p {{ max-width: 76ch; }}
  .note {{ background: #e3eee6; padding: 13px 16px; border-left: 4px solid #25816a; }}
  .scroll {{ overflow: auto; }} table {{ width: 100%; border-collapse: collapse; background: white; font-variant-numeric: tabular-nums; }}
  td, th {{ padding: 11px 12px; border-bottom: 1px solid #e0e7e1; text-align: right; white-space: nowrap; }}
  td:first-child, th:first-child {{ text-align: left; }} th {{ background: #e8ece5; }}
  img {{ display: block; width: 100%; height: auto; border: 1px solid #dce3dd; box-sizing: border-box; }}
  figure {{ margin: 1.5em 0; }} figcaption {{ margin-top: 8px; color: #435862; }}
  a {{ color: #125e4d; text-underline-offset: .15em; }}
  article {{ margin: 1.6em 0; padding-top: .4em; border-top: 1px solid #d4ded7; }} .labels {{ margin-top: 0; }}
  .links {{ display: flex; gap: 8px 20px; flex-wrap: wrap; }}
</style>
</head>
<body>
<main>
<header>
  <p>EEG 101 Sleep · Lesson 2 · Night 5 replay</p>
  <h1>From a 30-second waveform to an overnight hypnogram</h1>
  <p>Compare random forest and YASA ×5 from the NeuraDock half-difference with the PSG report across W, N1, N2, N3 and R.</p>
  <p class="links"><a href="Lesson02_Sleep_Staging.ipynb">Lesson notebook</a><a href="{href(outputs / 'predictions.csv')}">Per-epoch prediction CSV</a></p>
</header>

<p class="note">The reference comes from the original report’s staging rules, with one manually adjusted epoch. There is no independent full-night technician score. The figures below measure agreement with this report.</p>

<h2>Overnight predictions and primary comparison</h2>
<p>Both models score all {total} epochs. The primary comparison excludes {total - common} epochs where the central PSG EEG reached an ADC limit and calculates agreement and stage-level metrics on the remaining {common}.</p>
{overall_table}
<figure><img src="{href(outputs / 'hypnogram.png')}" alt="Overnight hypnograms for the PSG report, random forest and YASA ×5"><figcaption>The time axis starts at the report origin and shows all {total} epochs.</figcaption></figure>

<h2>Where the models disagree</h2>
<p>Recall divides by the number of epochs with that report label. Precision divides by the number with that predicted label. R stands for REM.</p>
{stage_table}
<figure><img loading="lazy" src="{href(outputs / 'confusion.png')}" alt="Five-stage confusion matrices for random forest and YASA ×5"><figcaption>Each row is a PSG report stage. Percentages are calculated within each row.</figcaption></figure>
<p>In the primary comparison, YASA ×5 agrees with {n1_matches}/{n1_total} N1 labels and {n3_matches}/{n3_total} N3 labels. The model scored {n3_to_n2} reported N3 epochs as N2 and {wake_to_r} reported W epochs as R.</p>
<p>Of {int(report_r.sum())} reported R epochs, {r_reference_noise} carry a PSG reference-noise flag. The primary comparison applies the same digital-rail rule to R as to the other stages.</p>
<figure><img loading="lazy" src="{href(outputs / 'per_stage.png')}" alt="Recall for each of five sleep stages for both models"></figure>

<h2>How the replay was reconstructed</h2>
<p>The replay reuses {reused} epochs, recovers {contiguous} from continuous samples and resamples the recorded samples of {resampled} in sequence to a fixed length. Resampling changes timing around gaps, which can affect spectra and waveforms. All epochs enter inference and device quality flags remain in the per-epoch table.</p>
<p>The random forest uses the device half-difference at the original scale. YASA uses the same trace multiplied by five and treats the overnight replay as one sequence. The multiplier is a replay setting. Device gain was not independently calibrated.</p>

<h2>Guided waveform cases</h2>
<p>Compare the waveforms, PSG report and predictions for the same 30 seconds. Identify what is visible, then state which channel or adjacent interval would help check it.</p>
{case_section}

<h2>Comparison across all reported epochs</h2>
<p>This summary includes the epochs where central PSG EEG reached a digital rail.</p>
{all_table}
<p class="links"><a href="{href(outputs / 'summary.csv')}">Overall metrics</a><a href="{href(outputs / 'per_stage.csv')}">Metrics by stage</a><a href="{href(outputs / 'rf_confusion.csv')}">RF confusion matrix CSV</a><a href="{href(outputs / 'yasa_confusion.csv')}">YASA ×5 confusion matrix CSV</a><a href="{href(outputs / 'errors.csv')}">Disagreements CSV</a><a href="{href(outputs / 'metadata.json')}">Replay methods and provenance</a></p>
</main>
</body>
</html>
'''
    page.write_text(html, encoding='utf-8')
