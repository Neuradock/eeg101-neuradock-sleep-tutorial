"""Compare both Night 5 predictions with the existing PSG report labels."""
from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix


STAGES = ['W', 'N1', 'N2', 'N3', 'R']
MODELS = {'rf': 'Random Forest', 'yasa': 'YASA ×5'}
COLORS = {'rf': '#17816f', 'yasa': '#7352ad'}


def normalize(series):
    return series.astype('string').str.strip().str.upper().replace({'REM': 'R', 'WAKE': 'W'})


def read_predictions(path, tag, frame):
    table = pd.read_csv(path)
    if not {'epoch_id', 'prediction'}.issubset(table):
        raise ValueError(f'{path.name} requires epoch_id and prediction columns')
    if table['epoch_id'].duplicated().any() or not table['epoch_id'].isin(frame['epoch_id']).all():
        raise ValueError(f'{path.name} contains duplicate or unknown epoch identifiers')
    table['prediction'] = normalize(table['prediction'])
    unknown = table['prediction'].dropna()
    if not unknown.isin(STAGES + ['UNSCORED', 'NO_PREDICTION', 'INVALID', 'BAD', 'NA']).all():
        raise ValueError(f'{path.name} contains unknown prediction labels: {unknown.unique()}')
    table['prediction'] = table['prediction'].where(table['prediction'].isin(STAGES))
    table = table.rename(columns=lambda c: c if c == 'epoch_id' else tag if c == 'prediction' else f'{tag}_{c}')
    return frame.merge(table, on='epoch_id', how='left', validate='one_to_one')


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def macro(values):
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)) if np.isfinite(values).any() else np.nan


def scores(frame, tag, mask, eligible, split):
    ref, pred = frame.loc[mask, ['psg_ref', tag]].to_numpy().T
    cm = confusion_matrix(ref, pred, labels=STAGES) if len(ref) else np.zeros((5, 5), dtype=int)
    size = int(cm.sum())
    rows = []
    for i, stage in enumerate(STAGES):
        support, predicted = int(cm[i].sum()), int(cm[:, i].sum())
        tp = int(cm[i, i]); fp = predicted - tp; fn = support - tp; tn = size - tp - fp - fn
        rows.append(dict(model=tag, stage=stage, support=support, predicted=predicted, tp=tp,
                         precision=ratio(tp, predicted), recall=ratio(tp, support),
                         specificity=ratio(tn, tn + fp), f1=ratio(2 * tp, 2 * tp + fp + fn)))
    summary = dict(model=tag, split=split, n_eligible=int(eligible.sum()), n_compared=size,
                   coverage=ratio(size, int(eligible.sum())), accuracy=ratio(int(cm.trace()), size),
                   balanced_accuracy=macro([row['recall'] for row in rows]),
                   macro_f1=macro([row['f1'] for row in rows]),
                   kappa=cohen_kappa_score(ref, pred, labels=STAGES) if size and len(set(ref) | set(pred)) > 1 else np.nan)
    return summary, rows, cm


def plot_hypnogram(frame, dest, *, model_names=MODELS):
    code = {'W': 4, 'R': 3, 'N1': 2, 'N2': 1, 'N3': 0}
    t = np.r_[frame['start_s'], frame['start_s'].iloc[-1] + 30] / 3600
    fig, axes = plt.subplots(3, 1, figsize=(12, 5.8), sharex=True, layout='constrained')
    for ax, col, label, color in zip(axes, ['psg_ref', 'rf', 'yasa'],
                                    ['PSG report', model_names['rf'], model_names['yasa']], ['#25384f', *COLORS.values()]):
        y = frame[col].map(code).astype(float).to_numpy()
        ax.step(t, np.r_[y, y[-1]], where='post', linewidth=.9, color=color)
        ax.set_yticks(list(code.values()), list(code))
        ax.set_ylim(-.4, 4.4)
        ax.set_title(label, loc='left', fontweight='semibold')
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[-1].set_xlabel('Hours from the start of the paired recording')
    axes[-1].set_xlim(t[0], t[-1])
    fig.suptitle('Night 5 | 30-second sleep stages')
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def plot_confusion(matrices, dest, *, model_names=MODELS):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.7), layout='constrained')
    for ax, tag in zip(axes, MODELS):
        cm = matrices[tag]
        n = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, n, out=np.zeros(cm.shape, dtype=float), where=n > 0)
        ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
        for i, j in np.ndindex(cm.shape):
            value = f'{cm[i, j]}\n{norm[i, j]:.0%}' if n[i, 0] else '—'
            ax.text(j, i, value, va='center', ha='center', fontsize=9,
                    color='white' if norm[i, j] > .55 else '#183454')
        ax.set_xticks(range(len(STAGES)), STAGES)
        ax.set_yticks(range(len(STAGES)), STAGES)
        ax.set(xlabel='Predicted stage', ylabel='PSG report stage', title=model_names[tag])
    fig.suptitle('Agreement with PSG report | same scored epochs')
    fig.savefig(dest, dpi=170)
    plt.close(fig)


def plot_per_stage(per_stage, dest, *, model_names=MODELS):
    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    x = np.arange(len(STAGES))
    for i, tag in enumerate(MODELS):
        t = per_stage[per_stage['model'] == tag].set_index('stage').reindex(STAGES)
        bars = ax.bar(x + (i - .5) * .34, t['recall'], .34, color=COLORS[tag], label=model_names[tag])
        ax.bar_label(bars, labels=[f'{v:.0%}' if np.isfinite(v) else 'N/A' for v in t['recall']],
                     padding=3, fontsize=9)
    support = per_stage[per_stage['model'] == 'rf'].set_index('stage').reindex(STAGES)['support']
    ax.set_xticks(x, [f'{stage}\n(n={support[stage]})' for stage in STAGES])
    ax.set_ylim(0, 1.15)
    ax.set(ylabel='Recall vs. PSG report', title='Stage-by-stage recall | same scored epochs')
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1.0))
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.18)
    fig.savefig(dest, dpi=170)
    plt.close(fig)
