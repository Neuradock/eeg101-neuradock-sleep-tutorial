"""Band-limited slow-wave cycles and their within-night slopes."""

import matplotlib.pyplot as plt
import numpy as np

from .event_methods import (
    CHANNEL_COLORS, EPOCH_SECONDS, NREM, bandpass, blocks, epoch_at, median, minutes,
    robust_location_scale, samples_per_epoch, save_figure, settings, slow_cycles, summary,
    table, timestamp,
)


FIELDS = ('channel', 'stage', 'epoch_id', 'nrem_segment', 'eligible_nrem_s', 'start_s',
          'prior_positive_s', 'trough_s', 'positive_s', 'stop_s', 'duration_s', 'negative_peak',
          'positive_peak', 'peak_to_peak', 'down_slope', 'up_slope', 'amplitude_unit',
          'slope_unit', 'threshold_peak_to_peak', 'run_first_epoch', 'run_trough_sample')


def run(ctx):
    opts = settings(ctx)
    band = opts.get('slow_wave_band_hz', (.5, 4.))
    multiplier = opts.get('slow_wave_peak_to_peak_mad', 2.)
    fraction = opts.get('slow_wave_tail_fraction', .30)
    duration = opts.get('slow_wave_duration_s', (.25, 2.))
    if multiplier <= 0 or not 0 < fraction < .5 or not 0 < duration[0] <= duration[1]:
        raise ValueError('Invalid slow-wave threshold, tail fraction, or duration')
    guard = round(ctx.fs)
    result, events, series = [], [], {}
    for channel in ctx.signals:
        filtered = {first: bandpass(signal, ctx.fs, band) for first, signal in blocks(ctx, channel)}
        if not filtered:
            continue
        _, scale = robust_location_scale(np.concatenate([wave[guard:-guard] for wave in filtered.values()]))
        if scale <= np.finfo(float).eps:
            continue
        threshold = multiplier * scale
        series[channel] = filtered
        selected = np.asarray(ctx.usable[channel]) & np.isin(ctx.epoch_stage, NREM)
        start_of_epoch = (np.cumsum(selected) - selected) * EPOCH_SECONDS
        valid_seconds = np.count_nonzero(selected) * EPOCH_SECONDS
        for first, wave in filtered.items():
            for start, trough, positive, stop, prior in slow_cycles(wave, ctx.fs, duration):
                amp = float(wave[positive] - wave[trough])
                if amp < threshold:
                    continue
                epoch = epoch_at(ctx, first, trough)
                eligible_clock = start_of_epoch[epoch] + (trough % samples_per_epoch(ctx)) / ctx.fs
                segment = 'early' if eligible_clock < fraction * valid_seconds else 'middle'
                if eligible_clock >= (1 - fraction) * valid_seconds:
                    segment = 'late'
                events.append(dict(channel=channel, stage=ctx.epoch_stage[epoch], epoch_id=epoch,
                                   nrem_segment=segment, eligible_nrem_s=eligible_clock,
                                   start_s=timestamp(ctx, first, start), prior_positive_s=timestamp(ctx, first, prior),
                                   trough_s=timestamp(ctx, first, trough), positive_s=timestamp(ctx, first, positive),
                                   stop_s=timestamp(ctx, first, stop), duration_s=(stop - start) / ctx.fs,
                                   negative_peak=float(wave[trough]), positive_peak=float(wave[positive]),
                                   peak_to_peak=amp,
                                   down_slope=float((wave[prior] - wave[trough]) * ctx.fs / (trough - prior)),
                                   up_slope=amp * ctx.fs / (positive - trough), amplitude_unit=ctx.units[channel],
                                   slope_unit=f'{ctx.units[channel]}/s', threshold_peak_to_peak=threshold,
                                   run_first_epoch=first, run_trough_sample=trough))

    note = (f'Automated negative-plus-positive cycles bounded by downward zero crossings; '
            f'order 4 zero-phase Butterworth {band[0]:g}–{band[1]:g} Hz, {duration[0]:g}–{duration[1]:g} s, '
            f'peak-to-peak ≥ {multiplier:g} scaled MAD of pooled usable NREM on that channel. '
            f'Down and up slope magnitudes extend from the preceding positive peak to the trough '
            f'and from the trough to the following positive peak, respectively. '
            f'Early and late are first and last {100 * fraction:g}% of each channel’s usable N2+N3 time.')
    for channel in ctx.signals:
        ch_events = [event for event in events if event['channel'] == channel]
        scopes = [('N2+N3', ch_events, minutes(ctx, channel))]
        scopes += [(stage, [e for e in ch_events if e['stage'] == stage], minutes(ctx, channel, stage))
                   for stage in NREM]
        scopes += [(f'N2+N3 {group}', [e for e in ch_events if e['nrem_segment'] == group],
                    minutes(ctx, channel) * fraction) for group in ('early', 'late')]
        for stage, subset, exposure in scopes:
            count = len(subset)
            for metric, value, unit in (
                ('count', count if exposure and channel in series else None, 'events'),
                ('density', count / exposure if exposure and channel in series else None, 'events/min'),
                ('negative_peak', median(subset, 'negative_peak'), ctx.units[channel]),
                ('positive_peak', median(subset, 'positive_peak'), ctx.units[channel]),
                ('peak_to_peak', median(subset, 'peak_to_peak'), ctx.units[channel]),
                ('duration', median(subset, 'duration_s'), 's'),
                ('down_slope', median(subset, 'down_slope'), f'{ctx.units[channel]}/s'),
                ('up_slope', median(subset, 'up_slope'), f'{ctx.units[channel]}/s'),
            ):
                detail = note + (' No candidates or usable robust baseline for this selection.'
                                 if value is None else '')
                result.append(summary('slow_waves', metric, channel, stage, value, unit,
                                      count, exposure, detail))
    table(ctx, 'slow_wave_events.csv', FIELDS, events)
    plot(ctx, events, series, band, fraction, multiplier)
    return result


def plot(ctx, events, series, band, fraction, multiplier):
    fig, axes = plt.subplots(2, len(ctx.signals), figsize=(12.5, 6.6), squeeze=False, layout='constrained')
    for index, (channel, color) in enumerate(zip(ctx.signals, CHANNEL_COLORS)):
        detail, distribution = axes[:, index]
        selected = [e for e in events if e['channel'] == channel]
        if not selected:
            for ax in (detail, distribution):
                ax.text(.5, .5, 'Not available: no candidates', transform=ax.transAxes, ha='center')
            detail.set_title(channel)
            continue
        event = sorted(selected, key=lambda e: e['peak_to_peak'])[len(selected) // 2]
        t_trough = event['trough_s']
        wave = series[channel][event['run_first_epoch']]
        center = event['run_trough_sample']
        a, b = max(0, center - round(1.1 * ctx.fs)), min(len(wave), center + round(1.1 * ctx.fs))
        t = (np.arange(a, b) - center) / ctx.fs
        detail.plot(t, wave[a:b], color=color, lw=1.3)
        for name in ('prior_positive_s', 'trough_s', 'positive_s'):
            x = event[name] - t_trough
            if t[0] <= x <= t[-1]:
                detail.scatter(x, wave[center + round(x * ctx.fs)], color='#b67543', s=20, zorder=3)
        detail.axhline(0, color='#949da9', lw=.7)
        detail.set(xlabel='Seconds from trough', ylabel=ctx.units[channel],
                   title=f"{channel} | {event['stage']} candidate")
        positions, values, labels = [], [], []
        for position, (segment, key) in enumerate((s, k) for s in ('early', 'late') for k in ('down_slope', 'up_slope')):
            sample = [e[key] for e in selected if e['nrem_segment'] == segment]
            if sample:
                positions.append(position)
                values.append(sample)
                labels.append(f"{segment.title()}\n{key.split('_')[0]}\nn={len(sample)}")
        if not values:
            distribution.text(.5, .5, 'No early or late candidates', transform=distribution.transAxes, ha='center')
        else:
            distribution.boxplot(values, positions=positions, showfliers=False, widths=.6,
                                 medianprops={'color': color, 'linewidth': 1.7})
            distribution.set(xticks=positions, xticklabels=labels)
        distribution.set(ylabel=f'{ctx.units[channel]}/s',
                         title=f"First/last {fraction * 100:g}% | {minutes(ctx, channel):g} min usable N2+N3")
    fig.suptitle(f'Slow-wave candidates | {band[0]:g}–{band[1]:g} Hz | slopes are magnitudes\n'
                 f'Peak-to-peak threshold: {multiplier:g} scaled MAD of pooled usable N2+N3')
    save_figure(ctx, fig, 'slow_waves.png')
