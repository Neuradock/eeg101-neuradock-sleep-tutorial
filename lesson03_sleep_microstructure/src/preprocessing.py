"""Describe usable data before computing sleep features; visualize the stage and QC masks."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io_adapters import CHANNELS, STAGES, runs


def stage_counts(ctx):
    records = []
    for stage in STAGES:
        mask = ctx.epoch_stage == stage
        records.append(dict(stage=stage, all_epochs=int(mask.sum()), all_minutes=float(mask.sum())/2,
                            **{f'{channel}_epochs':int((mask & ctx.usable[channel]).sum()) for channel in CHANNELS}))
    return records


def reasons(ctx):
    e = ctx.epochs
    manual = e.psg_manual.eq(1)
    nd_bad = e.nd_integrity_ok.eq(0)
    return dict(
        n_epochs=len(e), duration_hours=float(len(e)*ctx.epoch_length_s/3600), sample_rate_hz=ctx.fs,
        source_mode='local replay', quality_policy=ctx.config.get('quality', {}),
        nd_integrity_pass=int((~nd_bad).sum()), nd_integrity_reject=int(nd_bad.sum()),
        nd_reasons={str(k):int(v) for k,v in e.loc[nd_bad,'nd_exclusion_reason'].value_counts().items()},
        nd_report_both_bad=int(e.nd_report_both_bad_s.gt(0).sum()),
        nd_report_onebad=int(e.nd_report_onebad_s.gt(0).sum()),
        nd_step_review_only=int(e.nd_step_ratio.gt(ctx.config['quality'].get('nd_step_review_threshold',40)).sum()),
        nd_max_timing_residual_s=float(e.nd_timing_residual_s.max()),
        psg_reference_noise=int(e.psg_ref_noise.eq(1).sum()), psg_manual_labels=int(manual.sum()),
        psg_c4_clipped_epochs=int(e.psg_c4_rails.gt(0).sum()), psg_f4_clipped_epochs=int(e.psg_f4_rails.gt(0).sum()),
        psg_c4_flat_epochs=int(e.psg_c4_flat.gt(0).sum()), psg_f4_flat_epochs=int(e.psg_f4_flat.gt(0).sum()),
        stage_counts=stage_counts(ctx), stage_source=ctx.provenance['reference'],
        channels={channel: dict(usable_epochs=int(ctx.usable[channel].sum()), usable_minutes=float(ctx.usable[channel].sum())/2,
                                 usable_n2_n3_minutes=float((ctx.usable[channel]&np.isin(ctx.epoch_stage,['N2','N3'])).sum())/2,
                                 longest_n2_s=max(((b-a)*30 for a,b in runs(ctx,channel,['N2'])),default=0),
                                 longest_n2_n3_s=max(((b-a)*30 for a,b in runs(ctx,channel,['N2','N3'])),default=0),
                                 units=ctx.units[channel]) for channel in CHANNELS},
        n1_r_sampling_limitation='PSG reference-noise mask excludes all R epochs; per-channel features for an empty stage are not available.',
        unverified=['Independent ND gain and electrode map', 'Physiological ground-truth staging',
                    'Independent ocular, muscular and movement scoring',
                    'ND hardware rail limits and original analogue filters'],
        line_noise_note='EDF header says 50/60 Hz hardware notch. The 100 Hz replay uses a 40 Hz cutoff; use native data to investigate post-acquisition line noise; replay alone cannot estimate raw line pickup.',
        config_sha256=ctx.config_hash, replay_sha256=ctx.provenance['aligned_npz_sha256'],
    )


def figure(ctx):
    t = np.r_[ctx.epoch_start_s,ctx.epoch_start_s[-1]+30] / 3600
    code = {'N3':0,'N2':1,'N1':2,'R':3,'W':4}
    values = [code[v] for v in ctx.epoch_stage]
    fig, axes = plt.subplots(2, 1, figsize=(9.9,4.6), height_ratios=[3,1.5], sharex=True, layout='constrained')
    axes[0].step(t, np.r_[values,values[-1]], where='post', color='#264f72', lw=1.15)
    axes[0].set_yticks(list(code.values()),list(code))
    axes[0].set_ylim(-.35,4.35)
    axes[0].set_title('PSG report stages (30-s windows)',loc='left',fontweight='semibold')
    for i,(name,color) in enumerate(zip(CHANNELS,['#08897d','#4c658f','#8060a6'])):
        state = np.r_[ctx.usable[name], ctx.usable[name][-1]]
        axes[1].fill_between(t,i-.32,i+.32,where=state,step='post',color=color)
    axes[1].set_yticks(range(len(CHANNELS)),['ND half','PSG C4-A1','PSG F4-A1'])
    axes[1].set_ylim(-.5,2.5)
    axes[1].set_title('Channel-specific QC: colored windows included',loc='left',fontweight='semibold')
    axes[1].set_xlabel('Hours from start of aligned report')
    axes[1].set_xlim(t[0],t[-1])
    for ax in axes:
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='x',alpha=.2)
    fig.savefig(ctx.figures/'quality.png',dpi=170)
    plt.close(fig)


def run(ctx):
    quality = reasons(ctx)
    (ctx.output/'quality_report.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    pd.DataFrame(quality['stage_counts']).to_csv(ctx.tables/'stage_coverage.csv',index=False)
    figure(ctx)
    return quality
