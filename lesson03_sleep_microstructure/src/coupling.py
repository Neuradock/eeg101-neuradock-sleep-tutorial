"""Slow-oscillation phase to sigma-amplitude coupling with run-local controls."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

from .event_methods import bandpass, blocks, save_figure, settings, summary, table


COLORS = {'sigma': '#126b7a', 'slow': '#805cad', 'fast': '#b46926'}
BIN_FIELDS = ('channel', 'stage', 'band', 'band_hz', 'phase_center_deg', 'mean_envelope',
              'unit', 'n_samples', 'mean_envelope_over_bin_mean', 'usable_minutes', 'so_cycles')
NULL_FIELDS = ('channel', 'stage', 'band', 'surrogate_id', 'tort_mi')


def tort_metrics(amplitude):
    """Normalized KL divergence and amplitude-weighted circular summary of phase bins."""
    weights = np.asarray(amplitude, dtype=float)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        return None, None, None
    probability = weights / weights.sum()
    nonzero = probability > 0
    count = len(probability)
    divergence = np.sum(probability[nonzero] * np.log(probability[nonzero] * count)) / np.log(count)
    divergence = float(np.clip(divergence, 0., 1.))
    centers = np.arange(count) * 2 * np.pi / count
    vector = np.sum(probability * np.exp(1j * centers))
    length = float(abs(vector))
    direction = float(np.degrees(np.angle(vector)) % 360) if length > 1e-12 else None
    return divergence, direction, length


def phase_sums(parts, bin_count, shift_min, rng=None):
    result = np.zeros(bin_count)
    for indices, envelope in parts:
        if rng is not None:
            offset = rng.integers(shift_min, len(envelope) - shift_min + 1)
            envelope = np.roll(envelope, offset)
        result += np.bincount(indices, weights=envelope, minlength=bin_count)
    return result


def run(ctx):
    opts = settings(ctx)
    so = opts.get('pac_so_band_hz', (.5, 1.25))
    bands = {'sigma': opts.get('pac_sigma_band_hz', (11., 16.)),
             'slow': opts.get('spindle_slow_band_hz', (9., 12.)),
             'fast': opts.get('spindle_fast_band_hz', (12., 16.))}
    bin_count = opts.get('pac_phase_bins', 18)
    n_surrogates = opts.get('pac_surrogates', 199)
    minimum_s = opts.get('pac_min_run_s', 30.)
    guard_s = opts.get('pac_guard_s', 3.)
    shift_s = opts.get('pac_min_shift_s', 5.)
    seed = opts.get('pac_seed', 101)
    if bin_count < 4 or n_surrogates < 1 or shift_s <= 0 or guard_s <= 0 or minimum_s <= 2 * (guard_s + shift_s):
        raise ValueError('PAC requires at least four bins and a segment long enough for edge trimming and shifts')
    guard = round(ctx.fs * guard_s)
    stride = max(1, round(ctx.fs / 25))
    shift_min = max(1, round(ctx.fs / stride * shift_s))
    step = 2 * np.pi / bin_count
    rng = np.random.default_rng(seed)
    centers = np.arange(bin_count) * 360 / bin_count
    result, bins, nulls = [], [], []
    for channel in ctx.signals:
        parts = {name: [] for name in bands}
        cycle_count = 0
        valid_samples = 0
        for _, signal in blocks(ctx, channel):
            if len(signal) / ctx.fs < minimum_s:
                continue
            phase = np.angle(hilbert(bandpass(signal, ctx.fs, so)))[guard:-guard]
            indices = (((phase[::stride] + step / 2.) % (2 * np.pi)) / step).astype(int)
            indices = np.minimum(indices, bin_count - 1)
            if len(indices) <= 2 * shift_min:
                continue
            cycle_count += int(np.count_nonzero(np.diff(phase) < -np.pi))
            valid_samples += len(phase)
            for name, edges in bands.items():
                envelope = np.abs(hilbert(bandpass(signal, ctx.fs, edges)))[guard:-guard:stride]
                parts[name].append((indices, envelope))
        counts = sum((np.bincount(idx, minlength=bin_count) for idx, _ in parts['sigma']),
                     np.zeros(bin_count, dtype=int))
        can_estimate = np.all(counts > 0) and cycle_count > 0
        exposure = valid_samples / ctx.fs / 60
        for name, edges in bands.items():
            mi = direction = length = p = None
            bandrange = f'{edges[0]:g}–{edges[1]:g} Hz'
            if can_estimate:
                means = phase_sums(parts[name], bin_count, shift_min) / counts
                mi, direction, length = tort_metrics(means)
                if mi is not None:
                    norm = means / np.mean(means)
                    for number, phase in enumerate(centers):
                        bins.append(dict(channel=channel, stage='N2+N3', band=name, band_hz=bandrange,
                                         phase_center_deg=phase, mean_envelope=means[number],
                                         unit=ctx.units[channel], n_samples=int(counts[number]),
                                         mean_envelope_over_bin_mean=norm[number], usable_minutes=exposure,
                                         so_cycles=cycle_count))
                    null = np.array([tort_metrics(phase_sums(parts[name], bin_count, shift_min, rng) / counts)[0]
                                     for _ in range(n_surrogates)])
                    p = (1. + np.count_nonzero(null >= mi)) / (1. + n_surrogates)
                    nulls.extend(dict(channel=channel, stage='N2+N3', band=name, surrogate_id=i, tort_mi=float(value))
                                 for i, value in enumerate(null, 1))
            note = (f'Order 4 zero-phase Butterworth, SO {so[0]:g}–{so[1]:g} Hz and {name} {bandrange}; '
                    f'Hilbert 0° = positive SO peak; 180° = trough in this derivation; polarity defines phase. '
                    f'{bin_count} phase bins, runs ≥ {minimum_s:g} s, trimmed {guard_s:g} s each edge; '
                    f'{n_surrogates} within-run circular shifts ≥ {shift_s:g} s in either direction, seed {seed}. '
                    f'Counts are estimated SO cycles, not detected spindles. P is descriptive and unadjusted; '
                    f'waveform filtering can also produce modulation.')
            for metric, value, unit in (('tort_mi', mi, 'dimensionless'),
                                        ('preferred_phase', direction, 'degrees'),
                                        ('mean_vector_length', length, 'dimensionless'),
                                        ('surrogate_p', p, 'dimensionless')):
                detail = note + (' Insufficient phase coverage or no direction when uniformly distributed.'
                                 if value is None else '')
                result.append(summary('coupling', f'{name}_{metric}', channel, 'N2+N3', value,
                                      unit, cycle_count, exposure, detail))
    table(ctx, 'coupling_phase_bins.csv', BIN_FIELDS, bins)
    table(ctx, 'coupling_surrogates.csv', NULL_FIELDS, nulls)
    plot(ctx, bins, result, so, n_surrogates, bin_count)
    return result


def plot(ctx, bins, results, so, n_surrogates, bin_count):
    fig, axes = plt.subplots(1, len(ctx.signals), figsize=(12.3, 4.9), squeeze=False,
                             sharey=True, layout='constrained')
    for ax, channel in zip(axes[0], ctx.signals):
        channel_bins = [r for r in bins if r['channel'] == channel]
        if not channel_bins:
            ax.set_title(channel)
            ax.text(.5, .5, 'Not available: no eligible PAC estimate', transform=ax.transAxes, ha='center')
            continue
        for band in COLORS:
            selected = [r for r in channel_bins if r['band'] == band]
            if not selected:
                continue
            row = next(r for r in results if r['channel'] == channel and r['metric'] == f'{band}_surrogate_p')
            phase_values = [r['phase_center_deg'] for r in selected]
            amplitude = [r['mean_envelope_over_bin_mean'] for r in selected]
            ax.plot(phase_values + [360], amplitude + amplitude[:1], color=COLORS[band], lw=1.5,
                    label=f"{band} {selected[0]['band_hz']} | p={row['value']:.3g}")
        ax.axhline(1, color='#a7b0ba', lw=.8)
        ax.axvline(180, color='#a7b0ba', lw=.7, ls=':')
        count = channel_bins[0]['so_cycles']
        exposure = channel_bins[0]['usable_minutes']
        ax.set(title=f'{channel} | {exposure:.1f} min, {count:,} SO cycles',
               xticks=[0, 90, 180, 270, 360], xlabel='SO phase (degrees)',
               ylabel='Envelope / mean across phase bins')
        ax.legend(frameon=False, fontsize=7, loc='best')
    fig.suptitle(f'SO–sigma phase amplitude coupling | N2+N3 | {so[0]:g}–{so[1]:g} Hz SO, 0° positive peak\n'
                 f'Tort MI on {bin_count} bins | {n_surrogates} within-run circular shifts, unadjusted p')
    save_figure(ctx, fig, 'coupling.png')
