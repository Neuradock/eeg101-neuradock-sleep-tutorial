"""Exploratory FOOOF spectra and a separately estimated native PSG 30–45 Hz slope."""

import csv
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import detrend, welch
from scipy.signal.windows import dpss


STAGES = ('W', 'N1', 'N2', 'N3', 'R')


def _write(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=fields.split())
        writer.writeheader()
        writer.writerows(rows)


def _fit(cls, frequencies, power, frequency_range, mode):
    model = cls(peak_width_limits=(.5, 8), max_n_peaks=5, min_peak_height=.05,
                peak_threshold=2, aperiodic_mode=mode, verbose=False)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            model.fit(frequencies, power, frequency_range)
    except (ValueError, FloatingPointError, RuntimeError):
        return None
    return model if model.has_model else None


def lendner_slopes(native_signal, fs, starts):
    """Per-epoch OLS slopes on 30–45 Hz log DPSS power, 0.5-Hz grid."""
    n = 30 * fs
    freq = np.arange(30, 45.01, .5)
    fft_bin = np.rint(freq * 30).astype(int)
    weights = dpss(n, NW=15, Kmax=29)
    logarithm = np.log10(freq)
    center_log = logarithm - logarithm.mean()
    slopes, fits = [], []
    for start in starts:
        signal = np.asarray(native_signal[int(start):int(start) + n], dtype=float)
        if len(signal) != n or not np.isfinite(signal).all() or np.ptp(signal) == 0:
            slopes.append(np.nan)
            fits.append(np.nan)
            continue
        z = detrend(signal, type='linear')
        tapered = np.fft.rfft(weights * z, axis=1)[:, fft_bin]
        power = 2 * np.mean(np.abs(tapered)**2, axis=0) / fs
        y = np.log10(np.maximum(power, np.finfo(float).tiny))
        center_y = y - y.mean()
        slope = float(center_log @ center_y / (center_log @ center_log))
        residual = center_y - slope * center_log
        slopes.append(slope)
        fits.append(float(1 - (residual @ residual) / (center_y @ center_y)) if np.ptp(y) > 0 else np.nan)
    return np.asarray(slopes), np.asarray(fits)


def run(ctx):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            from fooof import FOOOF
    except ImportError:
        FOOOF = None
    config = ctx.config.get('aperiodic', {})
    ranges = config.get('ranges_hz', [[2, 40], [4, 35]])
    options = [(tuple(bounds), False) for bounds in ranges] + [(tuple(ranges[0]), True)]
    minimum = int(config.get('minimum_epochs', 8))
    channels = list(ctx.signals)
    fig = plt.figure(figsize=(13, 7), layout='constrained')
    grid = fig.add_gridspec(2, len(channels))
    axes = [fig.add_subplot(grid[0, i]) for i in range(len(channels))]
    stages = np.asarray(ctx.epoch_stage)
    epochs = len(stages)
    n = round(30 * ctx.fs)
    out, bands, peaks, spectra, native_records = [], [], [], [], []

    def add(metric, channel, stage, value, unit, count, note, status='Exploratory'):
        out.append(dict(module='aperiodic', metric=metric, channel=channel, stage=stage, value=value,
                        unit=unit, n_events=count, minutes=count / 2,
                        status='Not available' if value is None else status, note=note))

    for column, channel in enumerate(channels):
        ax = axes[column]
        fitted_panel = False
        source = np.asarray(ctx.signals[channel]).reshape(epochs, n)
        selected = np.flatnonzero(ctx.usable[channel])
        window_n = round(8 * ctx.fs)
        spectra_by_epoch = np.full((epochs, window_n // 2 + 1), np.nan)
        if len(selected):
            f, psd = welch(source[selected], fs=ctx.fs, nperseg=window_n, axis=-1)
            spectra_by_epoch[selected, :] = psd
        else:
            f = np.fft.rfftfreq(window_n, 1 / ctx.fs)
        power_unit = f'({ctx.units[channel]})²/Hz'
        for stage in STAGES:
            chosen = selected[stages[selected] == stage]
            count = len(chosen)
            for frequency_range, knee in options:
                mode = 'knee' if knee else 'fixed'
                frequency_tag = '_'.join(f'{freq:g}' for freq in frequency_range)
                tag = f'{mode}_{frequency_tag}'
                meta = (f'FOOOF 1.1.1 {mode} {frequency_range[0]:g}–{frequency_range[1]:g} Hz; median Welch PSD across '
                        f'{count} eligible 30 s epochs, Hann 8 s / 50% overlap. Up to 5 Gaussian peaks; '
                        'width 0.5–8 Hz, height at least 0.05 log10 units and 2 residual SD. '
                        'Exponent is positive for decreasing fitted background.')
                power = np.median(spectra_by_epoch[chosen], axis=0) if count >= minimum else None
                if power is None:
                    model = None
                    meta += f' Fewer than {minimum} usable epochs.'
                elif FOOOF is None:
                    model = None
                    meta += ' FOOOF is unavailable; install the project requirements.'
                else:
                    model = _fit(FOOOF, f, np.maximum(power, np.finfo(float).tiny), frequency_range, mode)
                    if model is None:
                        meta += ' FOOOF did not return a fit.'
                exponent, offset, k, knee_hz, r2, error, peak_count = [None] * 7
                if model is not None:
                    par = model.aperiodic_params_
                    offset, exponent = float(par[0]), float(par[-1])
                    if knee:
                        k = float(par[1])
                        if k > 0 and exponent > 0:
                            with np.errstate(over='ignore', under='ignore'):
                                inferred_knee_hz = np.exp(np.log(k) / exponent)
                            if np.isfinite(inferred_knee_hz) and frequency_range[0] <= inferred_knee_hz <= frequency_range[1]:
                                knee_hz = float(inferred_knee_hz)
                        if knee_hz is None:
                            meta += ' Knee bend is nonpositive or outside the fitted range; no in-range knee is identified.'
                    r2, error, peak_count = float(model.r_squared_), float(model.error_), int(model.n_peaks_)
                    for center, height, width in model.peak_params_:
                        peaks.append(dict(channel=channel, stage=stage, fit=tag, center_hz=center,
                                          height_log10=height, bandwidth_hz=width, clean_epochs=count))
                    background = model.get_model(component='aperiodic', space='log')
                    full = model.get_model(component='full', space='log')
                    observed = model.power_spectrum
                    for hz, log_psd, bg, total in zip(model.freqs, observed, background, full):
                        spectra.append(dict(channel=channel, stage=stage, fit=tag, frequency_hz=hz,
                                            observed_log10_psd=log_psd, aperiodic_log10_psd=bg,
                                            full_log10_psd=total, periodic_log10_psd=total-bg))
                    if stage == 'N2' and frequency_range == tuple(ranges[0]):
                        if knee:
                            ax.plot(model.freqs, background, label='Knee background', ls=':', color='#9657a8')
                        else:
                            ax.plot(model.freqs, observed, label='Observed median PSD', lw=1.3, color='#253849')
                            ax.plot(model.freqs, background, label='Fixed background', lw=1.4, color='#027386')
                            ax.plot(model.freqs, full, label='Background + peaks', lw=1.1, ls='--', color='#d6604d')
                            fitted_panel = True
                bands.append(dict(channel=channel, stage=stage, fit=tag, low_hz=frequency_range[0],
                                  high_hz=frequency_range[1], clean_epochs=count, exponent=exponent,
                                  offset=offset, knee_parameter=k, knee_hz_in_range=knee_hz,
                                  fooof_r2=r2, mae_log10=error, n_gaussian_peaks=peak_count, psd_unit=power_unit))
                values = {'exponent': (exponent, ''), 'offset': (offset, f'log10 {power_unit}'),
                          'fooof_r2': (r2, ''), 'mae_log10': (error, 'log10 PSD'), 'n_peaks': (peak_count, 'peaks')}
                if knee:
                    values.update({'knee_parameter': (k, ''), 'knee_hz_in_range': (knee_hz, 'Hz')})
                for metric, (value, unit) in values.items():
                    add(f'{tag}_{metric}', channel, stage, value, unit, count, meta)
        n2_epochs = int(np.sum(stages[selected] == 'N2'))
        ax.set_title(f'{channel} · N2 · {n2_epochs} epochs / {n2_epochs / 2:g} min')
        ax.set_xlabel('Frequency [Hz]')
        ax.set_ylabel(f'log₁₀ PSD [{power_unit}]')
        if fitted_panel:
            ax.legend(loc='best', fontsize=7)
        else:
            ax.text(.5, .5, 'No report-N2 fit', transform=ax.transAxes, ha='center', va='center')

    native_cfg = ctx.native_psg if config.get('native_enabled', True) else None
    available_native = native_cfg is not None and native_cfg['fs'] >= 100 and 'PSG_C4' in ctx.usable
    n_ax = fig.add_subplot(grid[1, :(2 if len(channels) > 2 else 1)])
    native_note = ('Native C4–A1, 30 s linear-detrended epochs, 29 DPSS tapers (±0.5 Hz), 0.5 Hz grid; '
                   'OLS signed log10 PSD vs log10 frequency over 30–45 Hz. '
                   'Single-sensor use of the spectral estimator, with this recording’s QC and reference.')
    if available_native:
        kept = np.flatnonzero(ctx.usable['PSG_C4'])
        values, fits = lendner_slopes(native_cfg['signal'], native_cfg['fs'], native_cfg['epoch_start_sample'][kept])
        native_records = [dict(epoch=int(epoch), start_s=float(ctx.epoch_start_s[epoch]), stage=stages[epoch],
                               native_sample_rate_hz=native_cfg['fs'], signed_slope=value, r2=fit)
                          for epoch, value, fit in zip(kept, values, fits) if np.isfinite(value)]
    else:
        native_note += ' Eligible native input is unavailable or disabled.'
    n_ax.set_title(f'Native C4–A1 · Lendner 30–45 Hz · {len(native_records)} epochs')
    for position, stage in enumerate(STAGES):
        pool = [r for r in native_records if r['stage'] == stage]
        vals = np.asarray([r['signed_slope'] for r in pool])
        med = float(np.median(vals)) if len(vals) >= minimum else None
        valid_r2 = [r['r2'] for r in pool if np.isfinite(r['r2'])]
        med_r2 = float(np.median(valid_r2)) if len(valid_r2) >= minimum else None
        note = native_note + (f' Fewer than {minimum} eligible epochs.' if len(vals) < minimum else '')
        add('native_lendner_30_45_signed_slope_median', 'PSG_C4_native', stage, med, '', len(vals), note)
        add('native_lendner_30_45_ols_r2_median', 'PSG_C4_native', stage, med_r2, '', len(vals), note)
        if med is not None:
            n_ax.boxplot(vals, positions=[position], widths=.5, showfliers=False, manage_ticks=False)
        else:
            n_ax.text(position, .03, 'N/A', transform=n_ax.get_xaxis_transform(), ha='center', color='0.4')
    tick_labels = [f'{stage}\nN={sum(row["stage"] == stage for row in native_records)}' for stage in STAGES]
    n_ax.set_xticks(range(len(STAGES)), tick_labels)
    n_ax.set_xlim(-.5, len(STAGES) - .5)
    n_ax.set_ylabel('Signed log–log slope')
    if len(channels) > 1:
        key = fig.add_subplot(grid[1, -1])
        key.axis('off')
        key.text(.03, .7, 'Broad-band fit · background and peaks\n\nNative fit · signed high-frequency slope\n\nThe fitted quantities and signs differ.',
                 transform=key.transAxes, fontsize=10, va='top')
    fig.suptitle('Aperiodic background, periodic peaks, and native high-frequency slope')
    fig.savefig(ctx.figures / 'aperiodic.png', dpi=150)
    plt.close(fig)

    _write(ctx.tables / 'aperiodic_fits.csv',
           'channel stage fit low_hz high_hz clean_epochs exponent offset knee_parameter knee_hz_in_range fooof_r2 mae_log10 n_gaussian_peaks psd_unit', bands)
    _write(ctx.tables / 'aperiodic_peaks.csv', 'channel stage fit center_hz height_log10 bandwidth_hz clean_epochs', peaks)
    _write(ctx.tables / 'aperiodic_spectra.csv',
           'channel stage fit frequency_hz observed_log10_psd aperiodic_log10_psd full_log10_psd periodic_log10_psd', spectra)
    _write(ctx.tables / 'aperiodic_lendner_native_c4.csv', 'epoch start_s stage native_sample_rate_hz signed_slope r2', native_records)
    return out
