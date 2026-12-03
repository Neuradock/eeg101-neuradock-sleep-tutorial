"""Isolated K-complex morphology candidates and aligned post-event sigma envelopes."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

from .event_methods import (
    CHANNEL_COLORS, NREM, bandpass, blocks, epoch_at, median, minutes, robust_location_scale,
    save_figure, settings, slow_cycles, summary, table, timestamp,
)


FIELDS = ('channel', 'stage', 'epoch_id', 'onset_s', 'trough_s', 'positive_peak_s', 'stop_s',
          'negative_peak', 'positive_peak', 'peak_to_peak', 'duration_s', 'amplitude_unit',
          'baseline_sigma_envelope', 'post_sigma_envelope', 'post_vs_baseline_db',
          'threshold_peak_to_peak', 'run_first_epoch', 'run_trough_sample')
TRACE_FIELDS = ('channel', 'stage', 'time_from_trough_s', 'median_sigma_envelope_change_db',
                'q25_sigma_change_db', 'q75_sigma_change_db', 'n_events')


def isolated_cycles(wave, fs, duration, threshold, scale, isolation_s):
    strong = [cycle for cycle in slow_cycles(wave, fs, duration)
              if wave[cycle[1]] <= -1.5 * scale and wave[cycle[2]] - wave[cycle[1]] >= threshold]
    samples = isolation_s * fs
    for index, cycle in enumerate(strong):
        earlier = index > 0 and cycle[1] - strong[index - 1][1] < samples
        later = index + 1 < len(strong) and strong[index + 1][1] - cycle[1] < samples
        if not earlier and not later:
            yield cycle


def run(ctx):
    opts = settings(ctx)
    kc_band = opts.get('kc_band_hz', (.3, 4.))
    sigma_band = opts.get('pac_sigma_band_hz', (11., 16.))
    duration = opts.get('kc_duration_s', (.5, 2.))
    multiplier = opts.get('kc_peak_to_peak_mad', 4.)
    isolation = opts.get('kc_isolation_s', 2.)
    baseline = opts.get('kc_baseline_window_s', (-2.5, -1.))
    post = opts.get('kc_post_window_s', (.3, 1.5))
    if multiplier <= 0 or isolation <= 0 or not 0 < duration[0] <= duration[1]:
        raise ValueError('Invalid K-complex morphology options')
    if not baseline[0] < baseline[1] < 0 < post[0] < post[1]:
        raise ValueError('Expected baseline before and post-event sigma window after the trough')
    baseline_samples = [round(t * ctx.fs) for t in baseline]
    post_samples = [round(t * ctx.fs) for t in post]
    aligned = np.arange(baseline_samples[0], post_samples[1])
    guard = round(ctx.fs)
    if baseline_samples[0] == baseline_samples[1] or post_samples[0] == post_samples[1]:
        raise ValueError('K-complex response windows must span at least one sample')
    result, events, traces = [], [], []
    archived, responded = {}, {}
    for channel in ctx.signals:
        waveforms = {first: (bandpass(signal, ctx.fs, kc_band),
                             np.abs(hilbert(bandpass(signal, ctx.fs, sigma_band))))
                     for first, signal in blocks(ctx, channel)}
        if not waveforms:
            continue
        _, scale = robust_location_scale(np.concatenate([x[0][guard:-guard] for x in waveforms.values()]))
        if scale <= np.finfo(float).eps:
            continue
        archived[channel] = waveforms
        threshold = multiplier * scale
        normalized = []
        for first, (wave, envelope) in waveforms.items():
            for start, trough, positive, stop, _ in isolated_cycles(wave, ctx.fs, duration,
                                                                   threshold, scale, isolation):
                if trough + aligned[0] < guard or trough + aligned[-1] >= len(wave) - guard:
                    continue
                epoch = epoch_at(ctx, first, trough)
                baseline_env = float(np.mean(envelope[trough + baseline_samples[0]:trough + baseline_samples[1]]))
                post_env = float(np.mean(envelope[trough + post_samples[0]:trough + post_samples[1]]))
                db = None
                if baseline_env > np.finfo(float).eps and post_env > np.finfo(float).eps:
                    db = float(20 * np.log10(post_env / baseline_env))
                    ratio = np.maximum(envelope[trough + aligned] / baseline_env, np.finfo(float).eps)
                    normalized.append(20 * np.log10(ratio))
                events.append(dict(channel=channel, stage=ctx.epoch_stage[epoch], epoch_id=epoch,
                                   onset_s=timestamp(ctx, first, start), trough_s=timestamp(ctx, first, trough),
                                   positive_peak_s=timestamp(ctx, first, positive), stop_s=timestamp(ctx, first, stop),
                                   negative_peak=float(wave[trough]), positive_peak=float(wave[positive]),
                                   peak_to_peak=float(wave[positive] - wave[trough]), duration_s=(stop - start) / ctx.fs,
                                   amplitude_unit=ctx.units[channel], baseline_sigma_envelope=baseline_env,
                                   post_sigma_envelope=post_env, post_vs_baseline_db=db,
                                   threshold_peak_to_peak=threshold, run_first_epoch=first, run_trough_sample=trough))
        if normalized:
            responded[channel] = len(normalized)
            q25, med, q75 = np.quantile(normalized, [.25, .5, .75], axis=0)
            traces.extend(dict(channel=channel, stage='N2+N3', time_from_trough_s=sample / ctx.fs,
                               median_sigma_envelope_change_db=med[i], q25_sigma_change_db=q25[i],
                               q75_sigma_change_db=q75[i], n_events=len(normalized))
                          for i, sample in enumerate(aligned))

    note = (f'Automated isolated biphasic candidates in ongoing N2/N3, without stimulus markers; '
            f'order 4 zero-phase {kc_band[0]:g}–{kc_band[1]:g} Hz and {duration[0]:g}–{duration[1]:g} s; '
            f'negative peak ≤ −1.5 scaled MAD, peak-to-peak ≥ {multiplier:g} scaled MAD; '
            f'no other threshold-passing trough within ±{isolation:g} s; '
            f'complete within-run baseline and post window required. {sigma_band[0]:g}–{sigma_band[1]:g} Hz '
            f'Hilbert-envelope response is 20 log10(mean post / mean baseline), relative to the trough '
            f'({post[0]:g} to {post[1]:g} s versus {baseline[0]:g} to {baseline[1]:g} s). '
            f'Sigma envelope is not an independent spindle annotation or an arousal-threshold measure.')
    for channel in ctx.signals:
        for stage in ('N2+N3', *NREM):
            subset = [e for e in events if e['channel'] == channel and (stage == 'N2+N3' or e['stage'] == stage)]
            response = [e for e in subset if e['post_vs_baseline_db'] is not None]
            exposure = minutes(ctx, channel, stage)
            count = len(subset)
            valid_count = count if exposure and channel in archived else None
            for metric, value, unit, n in (
                ('count', valid_count, 'events', count),
                ('density', count / exposure if valid_count is not None else None, 'events/min', count),
                ('negative_peak', median(subset, 'negative_peak'), ctx.units[channel], count),
                ('positive_peak', median(subset, 'positive_peak'), ctx.units[channel], count),
                ('duration', median(subset, 'duration_s'), 's', count),
                ('post_sigma_change', median(response, 'post_vs_baseline_db'), 'dB', len(response)),
            ):
                detail = note + (' No usable baseline or no isolated candidates in this selection.'
                                 if value is None else '')
                result.append(summary('kcomplex', metric, channel, stage, value, unit, n, exposure, detail))
    table(ctx, 'kcomplex_events.csv', FIELDS, events)
    table(ctx, 'kcomplex_sigma_trace.csv', TRACE_FIELDS, traces)
    plot(ctx, events, archived, responded, traces, baseline, post, kc_band, sigma_band)
    return result


def plot(ctx, events, archived, responded, traces, baseline, post, kc_band, sigma_band):
    fig, axes = plt.subplots(2, len(ctx.signals), figsize=(12.8, 6.6), squeeze=False, layout='constrained')
    for index, (channel, color) in enumerate(zip(ctx.signals, CHANNEL_COLORS)):
        shape, response = axes[:, index]
        selected = [e for e in events if e['channel'] == channel]
        if not selected:
            for ax in (shape, response):
                ax.text(.5, .5, 'Not available: no isolated candidates', transform=ax.transAxes, ha='center')
            shape.set_title(channel)
            continue
        event = sorted(selected, key=lambda e: e['peak_to_peak'])[len(selected) // 2]
        wave, _ = archived[channel][event['run_first_epoch']]
        center = event['run_trough_sample']
        samples = np.arange(center - round(ctx.fs), center + round(ctx.fs))
        shape.plot((samples - center) / ctx.fs, wave[samples], color=color, lw=1.4)
        shape.axvline(0, color='#a7b0ba', ls=':', lw=.9)
        shape.axhline(0, color='#a7b0ba', lw=.7)
        shape.set(title=f"{channel} | {event['stage']} example", xlabel='Seconds from negative trough',
                  ylabel=f'{kc_band[0]:g}–{kc_band[1]:g} Hz ({ctx.units[channel]})')
        selected_trace = [e for e in traces if e['channel'] == channel]
        if selected_trace:
            t = [row['time_from_trough_s'] for row in selected_trace]
            response.plot(t, [row['median_sigma_envelope_change_db'] for row in selected_trace], color=color, lw=1.5)
            response.fill_between(t, [row['q25_sigma_change_db'] for row in selected_trace],
                                  [row['q75_sigma_change_db'] for row in selected_trace], color=color, alpha=.18)
            response.axhline(0, color='#a7b0ba', lw=.75)
        else:
            response.text(.5, .5, 'Not available: no usable response windows', transform=response.transAxes, ha='center')
        response.axvspan(*baseline, color='#c8d2dd', alpha=.27, lw=0.)
        response.axvspan(*post, color='#ede1a8', alpha=.36, lw=0.)
        response.set(title=f"{responded.get(channel, 0)} responses | {minutes(ctx, channel):g} min usable N2+N3",
                     xlabel='Seconds from negative trough', ylabel=f'{sigma_band[0]:g}–{sigma_band[1]:g} Hz sigma (dB)')
    fig.suptitle('Isolated K-complex candidates | pointwise sigma median and interquartile range\n'
                 f'Gray: baseline {baseline[0]:g} to {baseline[1]:g} s | Amber: post {post[0]:g} to {post[1]:g} s')
    save_figure(ctx, fig, 'kcomplex.png')
