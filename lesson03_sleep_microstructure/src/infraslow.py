"""Search for modulation of sigma power without joining discontinuous sleep runs."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, find_peaks, hilbert, peak_widths, sosfiltfilt, welch

from .io_adapters import runs


STAGE_GROUPS = {'N2': ('N2',), 'NREM': ('N1', 'N2', 'N3')}


def sigma_power_trace(signal, fs, sigma, edge):
    sos = butter(4, sigma, btype='bandpass', fs=fs, output='sos')
    envelope = np.abs(hilbert(sosfiltfilt(sos, signal)))
    samples_per_sec = int(fs)
    trimmed = envelope[edge * samples_per_sec : len(envelope) - edge * samples_per_sec]
    power = np.mean(trimmed.reshape(-1, samples_per_sec) ** 2, axis=1)
    return 10 * np.log10(np.maximum(power, np.finfo(float).tiny))


def modulation_peak(f, p, search_low, search_high):
    indices, properties = find_peaks(p, prominence=0)
    available = (f[indices] >= search_low) & (f[indices] <= search_high)
    positions = np.flatnonzero(available)
    if not len(positions):
        return None
    position = positions[np.argmax(properties['prominences'][positions])]
    peak = indices[position]
    width, _, _, _ = peak_widths(p, [peak], rel_height=.5)
    df = f[1] - f[0]
    return {'peak_hz': float(f[peak]), 'period_s': float(1 / f[peak]),
            'peak_power_db2_per_hz': float(p[peak]),
            'peak_prominence_db2_per_hz': float(properties['prominences'][position]),
            'half_prominence_bandwidth_hz': float(width[0] * df)}


def run(ctx):
    cfg = ctx.config.get('infraslow', {})
    sigma = tuple(cfg.get('sigma_hz', (11, 16)))
    search = tuple(cfg.get('search_hz', (.004, .09)))
    length = int(cfg.get('window_sec', 500))
    edge = int(cfg.get('edge_sec', 4))
    sensitivity = int(cfg.get('sensitivity_window_sec', 250))
    sample_count = int(30 * ctx.fs)
    channels = list(ctx.signals)
    fig, axes = plt.subplots(2, len(channels), squeeze=False, figsize=(13, 6), layout='constrained')
    outputs, spectra, segments = [], [], []
    for col, channel in enumerate(channels):
        signal = np.asarray(ctx.signals[channel])
        for row, (label, stages) in enumerate(STAGE_GROUPS.items()):
            ax = axes[row, col]
            ax.set_title(f'{channel} · {label}')
            ax.set_xlabel('Sigma-power modulation frequency [Hz]')
            ax.set_ylabel('Power spectral density [dB²/Hz]')
            grouped = [[], []]
            longest = 0
            for first, stop in runs(ctx, channel, stages):
                nseconds = (stop - first) * 30 - 2 * edge
                longest = max(longest, nseconds)
                segments.append(dict(channel=channel, stage=label, start_epoch=first, stop_epoch_exclusive=stop,
                                     start_s=float(ctx.epoch_start_s[first]), trimmed_seconds=max(0, nseconds),
                                     primary_eligible=int(nseconds >= length),
                                     sensitivity_eligible=int(nseconds >= sensitivity)))
                if nseconds < min(length, sensitivity):
                    continue
                trace = sigma_power_trace(signal[first * sample_count : stop * sample_count], ctx.fs, sigma, edge)
                for index, window in enumerate((length, sensitivity)):
                    if len(trace) >= window:
                        overlap = window // 2
                        f, p = welch(trace, fs=1, window='hann', nperseg=window, noverlap=overlap,
                                     detrend='linear')
                        windows = 1 + (len(trace) - window) // (window - overlap)
                        grouped[index].append((f, p, windows, len(trace)))
            for index, window in enumerate((length, sensitivity)):
                mode = '' if index == 0 else 'sensitivity_'
                usable_runs = grouped[index]
                windows = sum(x[2] for x in usable_runs)
                seconds = sum(x[3] for x in usable_runs)
                low = max(search[0], 2 / window)
                note = (f'Sigma {sigma[0]:g}–{sigma[1]:g} Hz, 1 s mean squared Hilbert envelope in dB; '
                        f'{window} s Hann Welch windows, linear detrend, edges {edge} s trimmed; '
                        f'search {low:.4f}–{search[1]:.4f} Hz (at least two cycles per window). '
                        f'{len(usable_runs)} independent runs, {windows} overlapping windows. '
                        'Reference at 0.02 Hz is visual context only.')
                values = {'usable_runs': (len(usable_runs), 'runs'), 'welch_windows': (windows, 'windows'),
                          'longest_candidate_run': (longest, 's'), 'peak_hz': (None, 'Hz'), 'period_s': (None, 's'),
                          'peak_power_db2_per_hz': (None, 'dB²/Hz'), 'peak_prominence_db2_per_hz': (None, 'dB²/Hz'),
                          'half_prominence_bandwidth_hz': (None, 'Hz'), 'peak_envelope_rms': (None, 'dB RMS'),
                          'cycles_longest_supported_run': (None, 'cycles')}
                if usable_runs:
                    f = usable_runs[0][0]
                    p = np.average([x[1] for x in usable_runs], axis=0, weights=[x[2] for x in usable_runs])
                    peak = modulation_peak(f, p, low, search[1])
                    mask = (f >= low) & (f <= search[1])
                    color = '#027386' if index == 0 else '#d6604d'
                    ax.plot(f[mask], p[mask], label=f'{window} s / {windows} windows / {seconds / 60:.1f} min',
                            color=color,
                            ls='-' if index == 0 else '--', alpha=1 if index == 0 else .7)
                    for freq, power in zip(f[mask], p[mask]):
                        spectra.append(dict(channel=channel, stage=label, window_s=window,
                                            frequency_hz=freq, power_db2_per_hz=power, windows=windows,
                                            runs=len(usable_runs), usable_minutes=seconds / 60))
                    if peak:
                        for item, value in peak.items():
                            values[item] = (value, values[item][1])
                        center, width = peak['peak_hz'], peak['half_prominence_bandwidth_hz']
                        around = np.abs(f - center) <= max((f[1] - f[0]) / 2, width / 2)
                        values['peak_envelope_rms'] = (float(np.sqrt(p[around].sum() * (f[1] - f[0]))), 'dB RMS')
                        values['cycles_longest_supported_run'] = (float(max(x[3] for x in usable_runs) * center), 'cycles')
                        ax.scatter([center], [peak['peak_power_db2_per_hz']], s=22, color=color, zorder=4)
                        note += ' Peak selected by within-range prominence; RMS integrates local spectral power across the centered half-prominence width.'
                    else:
                        note += ' No local maximum within the searchable interval.'
                else:
                    note += f' No eligible continuous run; longest was {longest} s after trimming.'
                for metric, (value, unit) in values.items():
                    status = 'Not available' if value is None else 'Exploratory' if metric not in ('usable_runs', 'welch_windows', 'longest_candidate_run') else 'OK'
                    outputs.append(dict(module='infraslow', metric=mode + metric, channel=channel, stage=label,
                                        value=value, unit=unit, n_events=windows, minutes=seconds / 60,
                                        status=status, note=note))
            if any(grouped):
                ax.axvline(.02, ls=':', lw=1, color='0.5')
                ax.legend(loc='best', fontsize=7)
            else:
                ax.text(.5, .5, f'No eligible windows\nLongest clean span: {longest} s',
                        transform=ax.transAxes, ha='center', va='center', color='0.4')
            ax.set_xlim(search)
    fig.suptitle(f'Infraslow modulation of {sigma[0]:g}–{sigma[1]:g} Hz sigma power')
    fig.savefig(ctx.figures / 'infraslow.png', dpi=150)
    plt.close(fig)
    for name, records, fields in [('infraslow_spectra.csv', spectra,
                                  'channel stage window_s frequency_hz power_db2_per_hz windows runs usable_minutes'),
                                 ('infraslow_continuous_runs.csv', segments,
                                  'channel stage start_epoch stop_epoch_exclusive start_s trimmed_seconds primary_eligible sensitivity_eligible')]:
        with (ctx.tables / name).open('w', newline='', encoding='utf-8') as target:
            writer = csv.DictWriter(target, fieldnames=fields.split())
            writer.writeheader()
            writer.writerows(records)
    return outputs
