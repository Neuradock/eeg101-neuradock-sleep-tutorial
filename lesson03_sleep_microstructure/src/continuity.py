"""Transitions, WASO, and observed NREM-bout survival in the report hypnogram."""

import csv

import matplotlib.pyplot as plt
import numpy as np


STAGES = ('W', 'N1', 'N2', 'N3', 'R')
NREM = ('N1', 'N2', 'N3')


def bouts_from_stages(stages, starts, epoch_s=30):
    stages, starts = np.asarray(stages), np.asarray(starts)
    if not len(stages):
        return []
    nrem = np.isin(stages, NREM)
    valid = np.isin(stages, STAGES)
    links = np.isclose(np.diff(starts), epoch_s, rtol=0, atol=.02)
    start_flags = nrem & ~np.r_[False, nrem[:-1] & links]
    end_flags = nrem & ~np.r_[nrem[1:] & links, False]
    bouts = []
    for begin, end in zip(np.flatnonzero(start_flags), np.flatnonzero(end_flags)):
        starts_observed = begin > 0 and links[begin - 1] and valid[begin - 1]
        exit_observed = end < len(stages) - 1 and links[end] and valid[end + 1]
        bouts.append(dict(start_epoch=int(begin), end_epoch_inclusive=int(end),
                          start_s=float(starts[begin]), duration_minutes=(int(end - begin) + 1) * epoch_s / 60,
                          entry_from=stages[begin - 1] if starts_observed else '',
                          exit_to=stages[end + 1] if exit_observed else '',
                          left_censored=int(not starts_observed), right_censored=int(not exit_observed)))
    return bouts


def kaplan_meier(bouts):
    eligible = [b for b in bouts if not b['left_censored']]
    rows = []
    probability = 1.0
    at_risk = len(eligible)
    for time in sorted({b['duration_minutes'] for b in eligible}):
        ending = [b for b in eligible if b['duration_minutes'] == time]
        censored = sum(b['right_censored'] for b in ending)
        events = len(ending) - censored
        probability *= 1 - events / at_risk
        rows.append(dict(duration_minutes=time, at_risk=at_risk, observed_exits=events,
                         right_censored=censored, probability=probability))
        at_risk -= len(ending)
    return rows


def _write(path, names, rows):
    with path.open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def run(ctx):
    starts = np.asarray(ctx.epoch_start_s)
    stages = np.asarray(ctx.epoch_stage)
    valid = np.isin(stages, STAGES)
    adjacent = np.isclose(np.diff(starts), 30, rtol=0, atol=.02) & valid[:-1] & valid[1:]
    left, right = stages[:-1][adjacent], stages[1:][adjacent]
    count = np.asarray([[np.sum((left == a) & (right == b)) for b in STAGES] for a in STAGES])
    denom = count.sum(axis=1, keepdims=True)
    probability = np.divide(count, denom, out=np.full(count.shape, np.nan), where=denom > 0)
    transition_columns = ['from_stage', 'to_stage', 'count', 'from_total', 'probability']
    _write(ctx.tables / 'continuity_transitions.csv', transition_columns,
           [dict(zip(transition_columns, (a, b, count[i, j], denom[i, 0], probability[i, j])))
            for i, a in enumerate(STAGES) for j, b in enumerate(STAGES)])
    sleep = np.flatnonzero(np.isin(stages, STAGES[1:]))
    waso, missing = None, None
    if len(sleep):
        waso = int(np.sum(stages[sleep[0] : sleep[-1] + 1] == 'W')) * .5
        duration = (starts[sleep[-1]] - starts[sleep[0]]) / 60 + .5
        missing = max(0, duration - .5 * np.sum(valid[sleep[0]:sleep[-1] + 1]))
    bouts = bouts_from_stages(stages, starts)
    km = kaplan_meier(bouts)
    bout_cols = ['start_epoch', 'end_epoch_inclusive', 'start_s', 'duration_minutes',
                 'entry_from', 'exit_to', 'left_censored', 'right_censored']
    _write(ctx.tables / 'continuity_nrem_bouts.csv', bout_cols, bouts)
    _write(ctx.tables / 'continuity_nrem_survival.csv',
           ['duration_minutes', 'at_risk', 'observed_exits', 'right_censored', 'probability'], km)
    count_exits = sum(b['exit_to'] == 'W' for b in bouts)
    out_rows = []

    def add(metric, value, unit, note, n_events=None, stage='all'):
        out_rows.append(dict(module='continuity', metric=metric, channel='PSG report hypnogram', stage=stage,
                             value=value, unit=unit, n_events=n_events, minutes=float(valid.sum() * .5),
                             status='Not available' if value is None else 'OK', note=note))

    changes = int(np.sum(left != right))
    add('transition_rate', changes * 120 / len(left) if len(left) else None, 'changes/h',
        'Denominator is consecutive valid 30 s epoch pairs times 0.5 min; all stage changes, not arousals.', changes)
    add('waso', waso, 'min', 'Wake minutes between first and last scored sleep epoch. Post-sleep terminal wake excluded.')
    add('waso_unknown_time', missing, 'min', 'Missing or unscored time in the WASO interval is excluded from wake count.')
    add('nrem_bouts', len(bouts), 'bouts', 'Any consecutive N1/N2/N3. REM ends NREM by definition without implying interruption.', len(bouts), 'NREM')
    add('nrem_to_wake_bouts', count_exits, 'bouts', 'Known transitions from NREM to W; a 30 s label does not resolve microarousals.', count_exits, 'NREM')
    median = next((r['duration_minutes'] for r in km if r['probability'] <= .5), None)
    add('nrem_bout_km_median', median, 'min', 'Observed exits are W or R. Gap/end censor on right; exclude bouts without observed onset.',
        sum(not b['left_censored'] for b in bouts), 'NREM')
    add('nrem_bout_right_censored', sum(b['right_censored'] for b in bouts), 'bouts', 'The next stage is unknown or the record stops.', stage='NREM')
    for index, stage in enumerate(STAGES):
        stay = probability[index, index]
        add('stay_probability', float(stay) if np.isfinite(stay) else None, 'fraction',
            'P(next stage equals current stage) among known adjacent pairs starting in this stage.', int(denom[index, 0]), stage)

    fig, (ax, risk) = plt.subplots(1, 2, figsize=(10, 4.7), layout='constrained')
    heat = ax.imshow(probability, vmin=0, vmax=1, cmap='Blues')
    ax.set_xticks(range(5), STAGES)
    ax.set_yticks(range(5), STAGES)
    ax.set_ylabel('Current report stage')
    ax.set_xlabel('Next report stage')
    ax.set_title(f'{len(left)} adjacent scored pairs')
    for (row, col), value in np.ndenumerate(probability):
        if np.isfinite(value):
            ax.text(col, row, f'{count[row,col]}\n{value:.0%}', ha='center', va='center',
                    color='white' if value > .5 else '#163049', fontsize=8)
    fig.colorbar(heat, ax=ax, label='Row-normalized probability')
    if km:
        risk.step([0, *[r['duration_minutes'] for r in km]], [1, *[r['probability'] for r in km]],
                  where='post', color='#027386')
        risk.scatter([r['duration_minutes'] for r in km if r['right_censored']],
                     [r['probability'] for r in km if r['right_censored']], marker='+', color='#d6604d')
    else:
        risk.text(.5, .5, 'No known bout starts', ha='center', va='center', transform=risk.transAxes)
    risk.set_xlabel('Continuous NREM-bout duration [min]')
    risk.set_ylabel('Probability still in bout')
    risk.set_ylim(0, 1.05)
    risk.set_title('NREM-bout survival · + marks censoring')
    fig.suptitle('Continuity in the 30-second PSG report hypnogram')
    fig.savefig(ctx.figures / 'continuity.png', dpi=150)
    plt.close(fig)
    return out_rows
