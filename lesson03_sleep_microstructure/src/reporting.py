"""Write the audit tables and a local single-night HTML report."""
from __future__ import annotations

from html import escape
from importlib import metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd


FIELDS = ['module','metric','channel','stage','value','unit','n_events','minutes','status','note']
SCOPE = ('This methods example uses one night of simultaneous EEG from one participant. The source materials describe the participant as healthy. '
         'The report describes signals and stage labels. Assessing AD or MCI, atrophy, neurotransmitter levels, synapse counts, metabolite clearance, '
         'or reliability across nights would require independent measurements and additional recordings.')
VIEWS = [
    ('Data quality and sleep stages', 'quality.png', 'Colored windows passed quality control for the corresponding derivation. Stage coverage and usable signal time use separate denominators.'),
    ('Slow-wave activity and Process S', 'homeostasis.png', 'The analysis separates 0.5–4 Hz power from power below 1 Hz. The time axis uses cumulative NREM. Inspect residuals and usable bins before interpreting the fit.'),
    ('Ascending and descending slow-wave slopes', 'slow_waves.png', 'Compare the first and last 30% of cumulative eligible N2/N3. Amplitude, morphology, and reference can affect slope.'),
    ('Slow and fast spindle candidates', 'spindles.png', 'Inspect broadband waveforms before the band-limited envelope. Divide counts by the actual time eligible for event detection.'),
    ('Coupling of slow oscillations and the sigma envelope', 'coupling.png', 'Set 0° at each derivation’s positive peak. Surrogates shift the amplitude only within each continuous segment.'),
    ('Infraslow modulation', 'infraslow.png', 'Candidate peaks come from continuous segments. Low-frequency resolution and the number of observed cycles limit interpretation.'),
    ('Aperiodic spectra', 'aperiodic.png', 'Interpret broadband spectral parameters and the native PSG 30–45 Hz fit separately.'),
    ('K-complex candidates', 'kcomplex.png', 'Align to negative peaks to examine later sigma activity. An evoked threshold estimate would require a stimulus experiment.'),
    ('Sleep continuity', 'continuity.png', 'Transitions are based on report labels. Count N2 to N3 or REM separately from transitions to wake.'),
]


def display(value):
    if value is None or pd.isna(value):
        return '—'
    if isinstance(value, (float, np.floating)):
        return f'{value:.4g}'
    return str(value)


def table(headers, values):
    head = ''.join(f'<th scope="col">{escape(x)}</th>' for x in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(display(x))}</td>' for x in row) + '</tr>' for row in values)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def write_report(ctx, quality, data, references):
    channel_rows = [(c,q['usable_epochs'],q['usable_minutes'],q['usable_n2_n3_minutes'],q['longest_n2_s'])
                    for c,q in quality['channels'].items()]
    row_table = table(['Signal', 'Usable epochs', 'Usable minutes', 'Usable N2/N3 minutes', 'Longest continuous N2 (s)'], channel_rows)
    stats = data[(data.channel == 'ND_half') | (data.module == 'continuity') | (data.module == 'trait')]
    wanted = ['module','metric','stage','value','unit','n_events','minutes','status']
    stat_table = table(['Module', 'Feature', 'Stage or fit range', 'Value', 'Unit', 'Count', 'Minutes', 'Status'], stats[wanted].itertuples(index=False, name=None))
    evidence_rows = []
    for row in references.itertuples(index=False):
        evidence_rows.append([row.topic, row.study, row.design, row.external_observation, row.inference_limit])
    evidence_table = table(['Topic', 'Study', 'Design', 'External evidence', 'Limits for this recording'], evidence_rows)
    sections = []
    for label, filename, caption in VIEWS:
        if not (ctx.figures / filename).is_file():
            continue
        sections.append(f'<section><h2>{label}</h2><figure><img src="../figures/{filename}" alt="{label}"><figcaption>{caption}</figcaption></figure></section>')
    links = ' · '.join(f'<a href="{escape(str(row.url),quote=True)}">{escape(str(row.study))}</a>' for row in references.itertuples())
    doc = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EEG 101 Sleep · Lesson 3 · Night 5 analysis</title>
<style>
  :root {{ font-family: system-ui,sans-serif; color:#172e37; background:#f3f5ef; }}
  body {{ margin:0; }} main {{ max-width:1080px; padding:40px clamp(18px,5vw,64px); margin:auto; }}
  header {{ border-top:5px solid #197663; padding:16px 0 22px; border-bottom:1px solid #c8d6ce; }}
  .kicker {{ color:#156f5e; font-weight:700; }} h1 {{ font-size:clamp(27px,5vw,50px); margin:.18em 0; }}
  h2 {{ margin:1.5em 0 .55em; }} p,figcaption {{ line-height:1.65; }} .scope {{ padding:14px 17px; background:#e1eee7; }}
  table {{ background:#fff; width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #dce4df; }} th {{ background:#e5ece7; }}
  .scroll {{ overflow:auto; }} figure {{ margin:0; }} img {{ display:block; max-width:100%; margin:0 auto; }}
  figcaption {{ margin:10px 0 16px; color:#3c565f; }} a {{ color:#116450; text-underline-offset:.15em; }}
  @page {{ size:A4; margin:14mm; }}
  @media print {{ :root {{ background:white; }} main {{ max-width:none; padding:0; }} section,figure {{ break-inside:avoid; }}
    .scroll {{ overflow:visible; }} table {{ font-size:9pt; }} th,td {{ padding:4px 6px; overflow-wrap:anywhere; }}
    tr {{ break-inside:avoid; }} thead {{ display:table-header-group; }} h2 {{ break-after:avoid; }} }}
</style>
<main><header><p class="kicker">EEG 101 Sleep · Lesson 3</p><h1>Sleep EEG and Cognitive Health Research</h1>
<p>Night 5 · {quality['n_epochs']} 30-second epochs · About {quality['duration_hours']:.2f} hours of paired recording</p></header>
<p class="scope">{SCOPE}</p>
<h2>Stage labels and quality control</h2><p>The contemporaneous rule-based PSG report provided the stages, with one manual adjustment. Independent full-night technician scoring was unavailable. Match epochs before comparing derivations with different usable times.</p>
{row_table}
<p><a href="../quality_report.json">Quality-control details and configuration hash</a> · <a href="../feature_summary.csv">Full feature table with conditions and notes</a></p>
{''.join(sections)}
<h2>NeuraDock results</h2><p>The full feature table also includes both PSG derivations. Peaks and events in the figures and tables are candidates produced by the lesson settings. Rows with unavailable results give their reason.</p>{stat_table}
<h2>How independent studies connect EEG and cognition</h2>{evidence_table}<p>{links}</p>
<h2>Data for the next study</h2><p>Collect paired recordings across multiple nights with the same device and reference, then assess blind manual scoring and repeatability. Preregister the hypotheses and quality criteria before collecting cognitive, imaging, or fluid measures. Validate on independent participants and account for age, medication, breathing events, and sleep state.</p>
</main></html>'''
    (ctx.reports/'report.html').write_text(doc,encoding='utf-8')


def write(ctx, quality, rows, root):
    rows = list(rows)
    rows.append(dict(module='trait',metric='multi-night ICC/CV',channel='ND_half',stage='NREM',value=None,
                     unit='',n_events=None,minutes=None,status='Not available',note='Only one night; no paired-night trait estimate.'))
    rows.append(dict(module='continuity',metric='stimulus arousal threshold',channel='PSG report hypnogram',stage='NREM',value=None,
                     unit='',n_events=None,minutes=None,status='Not available',note='No stimulus/verified arousal-marker experiment.'))
    data = pd.DataFrame(rows).reindex(columns=FIELDS)
    data['status'] = data['status'].replace({'ok':'OK'})
    data.to_csv(ctx.output/'feature_summary.csv',index=False)
    refs = pd.read_csv(Path(root)/'references/literature_matrix.csv')
    write_report(ctx,quality,data,refs)
    deps = {}
    for name in ['numpy','scipy','pandas','matplotlib','PyYAML','fooof']:
        try:
            deps[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            deps[name] = 'Not available'
    provenance = dict(source_mode='replay',sample_rate_hz=ctx.fs,channels=ctx.units,configuration_sha256=ctx.config_hash,
                      replay_sha256=ctx.provenance['aligned_npz_sha256'],stage_source=ctx.provenance['reference'],
                      dependencies=deps,data_status_counts=data['status'].value_counts().to_dict())
    (ctx.output/'run_manifest.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return data
