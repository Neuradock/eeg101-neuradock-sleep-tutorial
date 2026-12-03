"""Single-pass sigma packets with mutually exclusive slow and fast labels."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert

from .event_methods import (
    CHANNEL_COLORS, NREM, bandpass, blocks, epoch_at, median, minutes,
    robust_location_scale, samples_per_epoch, save_figure, settings, summary, table, timestamp,
)


FIELDS = ('channel', 'stage', 'epoch_id', 'kind', 'start_s', 'center_s', 'stop_s',
          'duration_s', 'peak_hz', 'peak_to_peak', 'unit', 'max_envelope',
          'lower_envelope_threshold', 'upper_envelope_threshold', 'run_first_epoch',
          'run_start_sample', 'run_stop_sample')


def sigma_envelope(signal, fs, band, smooth_s):
    filtered = bandpass(signal, fs, band)
    return filtered, uniform_filter1d(np.abs(hilbert(filtered)), max(1, round(fs * smooth_s)))


def packet_ranges(envelope, lower, upper, duration, fs, guard):
    edges = np.flatnonzero(np.diff(np.r_[False, envelope >= lower, False]))
    for start, stop in edges.reshape(-1, 2):
        if (start >= guard and stop <= len(envelope) - guard
                and duration[0] <= (stop - start) / fs <= duration[1]
                and np.max(envelope[start:stop]) >= upper):
            yield start, stop


def peak_frequency(filtered, fs, band):
    fft_length = max(len(filtered), round(fs * 8))
    frequency = np.fft.rfftfreq(fft_length, 1 / fs)
    spectrum = np.abs(np.fft.rfft(np.hanning(len(filtered)) * filtered, n=fft_length))
    keep = (frequency >= band[0]) & (frequency <= band[1])
    if not np.any(keep):
        raise ValueError('The spindle bands contain no FFT bins')
    return float(frequency[keep][np.argmax(spectrum[keep])])


def run(ctx):
    opts = settings(ctx)
    slow = opts.get('spindle_slow_band_hz', (9., 12.))
    fast = opts.get('spindle_fast_band_hz', (12., 16.))
    if not slow[0] < slow[1] == fast[0] < fast[1]:
        raise ValueError('Slow and fast spindle bands must have exactly one shared boundary')
    band = (slow[0], fast[1])
    smooth = opts.get('spindle_smooth_s', .15)
    multiplier = opts.get('spindle_envelope_mad', 2.5)
    duration = opts.get('spindle_duration_s', (.5, 3.))
    if not 0 < smooth <= duration[0] <= duration[1] or multiplier <= .75:
        raise ValueError('Invalid spindle duration, smoothing, or threshold')
    guard = round(ctx.fs)
    series = {}
    events = []
    result = []
    for channel in ctx.signals:
        filtered = {first: sigma_envelope(signal, ctx.fs, band, smooth)
                    for first, signal in blocks(ctx, channel)}
        if not filtered:
            continue
        center, scale = robust_location_scale(np.concatenate([x[1][guard:-guard] for x in filtered.values()]))
        if scale <= np.finfo(float).eps:
            continue
        lower, upper = center + .75 * scale, center + multiplier * scale
        for first, (sigma, envelope) in filtered.items():
            for start, stop in packet_ranges(envelope, lower, upper, duration, ctx.fs, guard):
                center_sample = (start + stop) // 2
                epoch = epoch_at(ctx, first, center_sample)
                peak = peak_frequency(sigma[start:stop], ctx.fs, band)
                kind = 'slow' if peak < fast[0] else 'fast'
                events.append(dict(channel=channel, stage=ctx.epoch_stage[epoch], epoch_id=epoch,
                                   kind=kind, start_s=timestamp(ctx, first, start),
                                   center_s=timestamp(ctx, first, center_sample), stop_s=timestamp(ctx, first, stop),
                                   duration_s=(stop - start) / ctx.fs, peak_hz=peak,
                                   peak_to_peak=float(np.ptp(sigma[start:stop])), unit=ctx.units[channel],
                                   max_envelope=float(np.max(envelope[start:stop])),
                                   lower_envelope_threshold=lower, upper_envelope_threshold=upper,
                                   run_first_epoch=first, run_start_sample=start, run_stop_sample=stop))
        series[channel] = filtered

    note = (f'Automated sigma packet candidates; Butterworth order 4 zero-phase, {band[0]:g}–{band[1]:g} Hz; '
            f'Hilbert amplitude smoothed {smooth:g} s; boundaries at median + 0.75 scaled MAD, '
            f'requires median + {multiplier:g} scaled MAD; duration {duration[0]:g}–{duration[1]:g} s. '
            f'Peak < {fast[0]:g} Hz is slow; peak ≥ {fast[0]:g} Hz is fast. Stage at event center.')
    for channel in ctx.signals:
        for stage in ('N2+N3', *NREM):
            exposure = minutes(ctx, channel, stage)
            for kind in ('slow', 'fast'):
                subset = [x for x in events if x['channel'] == channel and x['kind'] == kind
                          and (stage == 'N2+N3' or x['stage'] == stage)]
                count = len(subset)
                for metric, value, unit in (
                    ('count', count if channel in series and exposure else None, 'events'),
                    ('density', count / exposure if channel in series and exposure else None, 'events/min'),
                    ('duration', median(subset, 'duration_s'), 's'),
                    ('peak_to_peak', median(subset, 'peak_to_peak'), ctx.units[channel]),
                    ('peak_frequency', median(subset, 'peak_hz'), 'Hz'),
                ):
                    detail = note + (' No usable robust baseline.' if channel not in series else '')
                    if value is None and not count:
                        detail += ' No candidates in this selection.'
                    result.append(summary('spindle', f'{kind}_{metric}', channel, stage,
                                          value, unit, count, exposure, detail))
    table(ctx, 'spindle_events.csv', FIELDS, events)
    plot(ctx, events, series, result, band, fast[0], (smooth, duration, multiplier))
    return result


def plot(ctx, events, series, result, band, boundary, detector):
    smooth_s, durations, multiplier = detector
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.1), layout='constrained')
    density, duration = axes[0]
    for index, (channel, color) in enumerate(zip(ctx.signals, CHANNEL_COLORS)):
        subset = [r for r in result if r['channel'] == channel and r['stage'] == 'N2+N3'
                  and r['metric'].endswith('_density') and r['status'] == 'ok']
        if subset:
            density.bar(np.arange(len(subset)) + .22 * index, [r['value'] for r in subset], .21,
                        label=f"{channel} ({subset[0]['minutes']:g} min)", color=color)
        wave = [x['duration_s'] for x in events if x['channel'] == channel]
        if wave:
            duration.hist(wave, bins=np.linspace(*durations, 17), histtype='step', linewidth=1.6, color=color,
                          label=f'{channel} (n={len(wave)})')
    density.set(xticks=[.22, 1.22], xticklabels=[f'Slow: {band[0]:g}–<{boundary:g} Hz',
                                                f'Fast: {boundary:g}–{band[1]:g} Hz'],
                ylabel='Candidates / usable N2+N3 min')
    duration.set(xlabel='Packet duration (s)', ylabel='Candidate count')
    for ax in (density, duration):
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.text(.5, .5, 'Not available: no usable candidates', transform=ax.transAxes, ha='center')

    for ax, kind in zip(axes[1], ('slow', 'fast')):
        channel = next((key for key in ctx.signals if any(e['kind'] == kind and e['channel'] == key for e in events)), None)
        if channel is None:
            ax.text(.5, .5, f'No {kind} candidate', transform=ax.transAxes, ha='center')
            continue
        subset = [e for e in events if e['channel'] == channel and e['kind'] == kind]
        mid = np.median([e['duration_s'] for e in subset])
        nearby = [e for e in subset if abs(e['duration_s'] - mid) <= .20] or subset
        event = max(nearby, key=lambda item: example_sigma_fraction(ctx, series[channel], item))
        first = event['run_first_epoch']
        sigma, envelope = series[channel][first]
        start, stop = event['run_start_sample'], event['run_stop_sample']
        a, b = start - round(.4 * ctx.fs), stop + round(.4 * ctx.fs)
        t = (np.arange(a, b) - start) / ctx.fs
        raw_a = first * samples_per_epoch(ctx) + a
        raw = ctx.signals[channel][raw_a:raw_a + len(t)]
        ax.plot(t, raw - np.median(raw), color='#aab2be', lw=.9, label='Input, median centered')
        ax.plot(t, sigma[a:b], color='#14586a', lw=1.1, label=f'{band[0]:g}–{band[1]:g} Hz')
        ax.plot(t, envelope[a:b], color='#b46438', lw=1.2, label='Sigma envelope')
        ax.axvspan(0, event['duration_s'], color='#f5e4a8', alpha=.38)
        ax.set(title=f"{kind.title()} example: {channel} {event['stage']}, {event['peak_hz']:g} Hz",
               xlabel='Seconds from detected onset', ylabel=ctx.units[channel])
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle('Slow and fast spindle candidates | N2+N3 report masks\n'
                 f'{smooth_s:g} s envelope smoothing | threshold {multiplier:g} scaled MAD above median '
                 f'| {durations[0]:g}–{durations[1]:g} s duration')
    save_figure(ctx, fig, 'spindles.png')


def example_sigma_fraction(ctx, series, event):
    """Rank example packets by how visible their sigma is in the input trace."""
    first = event['run_first_epoch']
    start, stop = event['run_start_sample'], event['run_stop_sample']
    raw_start = first * samples_per_epoch(ctx) + start
    raw = ctx.signals[event['channel']][raw_start:raw_start + stop - start]
    sigma = series[first][0][start:stop]
    return np.std(sigma) / max(np.std(raw), np.finfo(float).eps)
