"""NREM band power and an exploratory within-night Process S fit."""

import csv
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import welch
from scipy.stats import t as student_t


NREM = ('N1', 'N2', 'N3')


def decay(t, initial_component, tau, asymptote):
    return initial_component * np.exp(-t / tau) + asymptote


def fit_decay(minutes, power):
    """Fit a nonnegative one-phase decline and report conditional fit uncertainty."""
    x, y = np.asarray(minutes), np.asarray(power)
    if len(x) < 5:
        return None, 'Insufficient bins for a three-parameter fit.'
    scale = np.median(y)
    if not np.isfinite(scale) or scale <= 0:
        return None, 'No positive band power scale.'
    yn = y / scale
    lower = (0, 1, 0)
    upper = (np.inf, 720, np.inf)
    start = (max(.05, yn[0] - yn[-1]), 60, max(.01, yn[-1]))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', OptimizeWarning)
            par, cov = curve_fit(decay, x, yn, p0=start, bounds=(lower, upper), max_nfev=3000)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        return None, f'Fit failed: {exc}'
    fitted = decay(x, *par) * scale
    residual = y - fitted
    ss = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(residual ** 2) / ss if ss > 0 else np.nan
    factor = np.array([scale, 1., scale])
    params = par * factor
    se = factor * np.sqrt(np.maximum(0, np.diag(cov)))
    half = student_t.ppf(.975, len(x) - 3) * se
    ci = np.column_stack([params - half, params + half])
    ci[~np.isfinite(ci)] = np.nan
    weak = (par[0] < .01 or par[1] < 1.01 or par[1] > 719.9 or par[2] < .01 or not np.isfinite(r2)
            or r2 < .1 or not np.isfinite(ci).all() or half[1] >= par[1])
    status = 'Poorly constrained decline; parameters are descriptive.' if weak else 'Exploratory fit.'
    return {'params': params, 'ci': ci, 'r2': r2, 'residual': residual, 'fitted': fitted,
            'rmse': float(np.sqrt(np.mean(residual ** 2))), 'weak': weak}, status


def nrem_bandpower(epochs, fs, swa, slow):
    nperseg = min(epochs.shape[-1], round(8 * fs))
    f, psd = welch(epochs, fs=fs, nperseg=nperseg, window='hann', axis=-1)
    bin_width = f[1] - f[0]
    swa_mask = (f >= swa[0]) & (f <= swa[1])
    slow_mask = (f >= slow[0]) & (f < slow[1])
    return psd[:, swa_mask].sum(axis=1) * bin_width, psd[:, slow_mask].sum(axis=1) * bin_width


def run(ctx):
    config = ctx.config.get('homeostasis', {})
    bin_minutes = float(config.get('bin_minutes', 15))
    minimum = int(config.get('min_epochs_per_bin', 10))
    swa_band = tuple(config.get('swa_hz', (.5, 4)))
    slow_band = tuple(config.get('so_hz', (.5, 1)))
    stages = np.asarray(ctx.epoch_stage)
    nrem = np.isin(stages, NREM)
    nrem_min = np.cumsum(nrem) * .5 - .25
    bin_id = np.floor(nrem_min / bin_minutes).astype(int)
    sample_count = int(30 * ctx.fs)
    output, records = [], []
    channel_names = list(ctx.signals)
    fig, axes = plt.subplots(2, len(channel_names), figsize=(13, 6), squeeze=False,
                             layout='constrained', sharex='col')
    for col, (channel, signal) in enumerate(ctx.signals.items()):
        unit = f'({ctx.units[channel]})²'
        chosen = np.flatnonzero(nrem & ctx.usable[channel])
        power, so = nrem_bandpower(np.asarray(signal).reshape(len(stages), sample_count)[chosen],
                                   ctx.fs, swa_band, slow_band) if len(chosen) else ([], [])
        kept_bins = []
        for index in np.unique(bin_id[nrem]):
            eligible = bin_id[chosen] == index
            expected = nrem & (bin_id == index)
            count = int(eligible.sum())
            entry = dict(channel=channel, stage='N1/N2/N3', bin_id=int(index),
                         cumulative_nrem_min=float(np.mean(nrem_min[expected])),
                         stage_epochs=int(expected.sum()), clean_epochs=count,
                         clean_n1=int(np.sum(stages[chosen][eligible] == 'N1')),
                         clean_n2=int(np.sum(stages[chosen][eligible] == 'N2')),
                         clean_n3=int(np.sum(stages[chosen][eligible] == 'N3')),
                         used_in_fit=int(count >= minimum),
                         swa_median=float(np.median(np.asarray(power)[eligible])) if count else '',
                         so_median=float(np.median(np.asarray(so)[eligible])) if count else '',
                         power_unit=unit, fitted_swa='', residual='')
            records.append(entry)
            if count >= minimum:
                kept_bins.append(entry)
        x = np.asarray([b['cumulative_nrem_min'] for b in kept_bins])
        y = np.asarray([b['swa_median'] for b in kept_bins])
        fit, note = fit_decay(x, y)
        ax, resid = axes[:, col]
        ax.set_title(f'{channel}  ·  {len(kept_bins)} bins / {len(chosen) / 2:g} min')
        ax.set_ylabel(f'Band power [{unit}]')
        ax.plot(x, [b['so_median'] for b in kept_bins], ':o', ms=3, label=f'{slow_band[0]:g} to <{slow_band[1]:g} Hz')
        ax.scatter(x, y, s=19, label=f'{swa_band[0]:g}–{swa_band[1]:g} Hz SWA', zorder=3)
        resid.set_xlabel('Cumulative report-labeled NREM [min]')
        resid.set_ylabel(f'Residual [{unit}]')
        resid.axhline(0, color='0.6', lw=1)
        info = f'{bin_minutes:g} min bins, minimum {minimum} clean epochs each. {note}'
        metrics = {'valid_bins': (len(kept_bins), 'bins'),
                   'swa_median_0p5_to_4': (float(np.median(power)), unit) if len(chosen) else (None, unit),
                   'so_median_0p5_to_lt1': (float(np.median(so)), unit) if len(chosen) else (None, unit)}
        names = (('s0', unit), ('tau', 'min'), ('s_inf', unit))
        if fit is not None:
            for b, f, delta in zip(kept_bins, fit['fitted'], fit['residual']):
                b.update(fitted_swa=float(f), residual=float(delta))
            grid = np.linspace(0, x[-1], 100)
            ax.plot(grid, decay(grid, *fit['params']), color='#d6604d', lw=2, label='Exponential fit')
            resid.scatter(x, fit['residual'], s=18, color='#d6604d')
            resid.set_title(f'R²={fit["r2"]:.2f}' + (' · weak fit' if fit['weak'] else ''))
            for index, (name, param_unit) in enumerate(names):
                metrics[name] = (float(fit['params'][index]), param_unit)
                for side, value in zip(('lo', 'hi'), fit['ci'][index]):
                    metrics[f'{name}_ci95_{side}'] = (float(value) if np.isfinite(value) else None, param_unit)
            metrics.update({'r2': (float(fit['r2']) if np.isfinite(fit['r2']) else None, ''),
                            'rmse': (fit['rmse'], unit)})
        else:
            resid.set_title('Process S fit unavailable')
            resid.set_yticks([])
            resid.text(.5, .6, 'Needs five eligible bins', transform=resid.transAxes,
                       ha='center', color='0.4')
            for name, param_unit in names:
                for suffix in ('', '_ci95_lo', '_ci95_hi'):
                    metrics[name + suffix] = (None, param_unit)
            metrics.update({'r2': (None, ''), 'rmse': (None, unit)})
        for metric, (value, units) in metrics.items():
            is_fit = metric not in ('valid_bins', 'swa_median_0p5_to_4', 'so_median_0p5_to_lt1')
            status = 'Not available' if value is None else 'Exploratory' if is_fit else 'OK'
            detail = info
            if '_ci95_' in metric:
                detail += (' Unconstrained local covariance/t interval; limits outside fit bounds indicate weak '
                           'identification, not plausible physiological values. Ignores between-bin dependence.')
            output.append(dict(module='homeostasis', metric=metric, channel=channel, stage='N1/N2/N3', value=value,
                               unit=units, n_events=len(kept_bins) if is_fit else len(chosen),
                               minutes=len(chosen) / 2, status=status, note=detail))
        ax.legend(loc='best', fontsize='small')
        ax.set_xlim(0, max(1., float(nrem.sum() * .5)))
    fig.suptitle(f'Slow-wave activity and within-night Process S model · {bin_minutes:g} min NREM bins')
    fig.savefig(ctx.figures / 'homeostasis.png', dpi=150)
    plt.close(fig)
    if records:
        with Path(ctx.tables, 'homeostasis_bins.csv').open('w', newline='', encoding='utf-8') as target:
            writer = csv.DictWriter(target, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return output
