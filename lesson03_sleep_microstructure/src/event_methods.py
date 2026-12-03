"""Shared rules for gap-safe candidate detection and tabulation."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .io_adapters import runs


NREM = ("N2", "N3")
EPOCH_SECONDS = 30
CHANNEL_COLORS = ("#167a6e", "#384c90", "#b16a2f")


def settings(ctx):
    return ctx.config.get("events", {})


def samples_per_epoch(ctx):
    return round(EPOCH_SECONDS * ctx.fs)


def bandpass(signal, fs, edges):
    """Fourth-order Butterworth in SOS form, applied forward and backward."""
    sos = butter(4, edges, fs=fs, btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal)


def blocks(ctx, channel, stages=NREM):
    periods = samples_per_epoch(ctx)
    for first, last in runs(ctx, channel, stages):
        signal = np.asarray(ctx.signals[channel][first * periods:last * periods], dtype=float)
        if not np.isfinite(signal).all():
            raise ValueError(f"Usable {channel} block at epoch {first} has nonfinite data")
        yield first, signal


def epoch_at(ctx, first, sample):
    return first + sample // samples_per_epoch(ctx)


def timestamp(ctx, first, sample):
    return float(ctx.epoch_start_s[first] + sample / ctx.fs)


def minutes(ctx, channel, stage=None):
    selected = (stage,) if stage in NREM else NREM
    return float(np.count_nonzero(np.asarray(ctx.usable[channel]) & np.isin(ctx.epoch_stage, selected))
                 * EPOCH_SECONDS / 60)


def robust_location_scale(signal):
    center = float(np.median(signal))
    return center, float(1.4826 * np.median(np.abs(signal - center)))


def median(events, key):
    return float(np.median([event[key] for event in events])) if events else None


def summary(module, metric, channel, stage, value, unit, count, exposure, note):
    available = value is not None and np.isfinite(value)
    return dict(module=module, metric=metric, channel=channel, stage=stage,
                value=float(value) if available else None, unit=unit, n_events=int(count),
                minutes=float(exposure), status="ok" if available else "Not available", note=note)


def table(ctx, filename, fields, rows):
    ctx.tables.mkdir(parents=True, exist_ok=True)
    with (ctx.tables / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_figure(ctx, fig, filename):
    ctx.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(ctx.figures / filename, dpi=180, facecolor="white")
    plt.close(fig)


def slow_cycles(signal, fs, duration, guard_s=1):
    """Return full negative-plus-positive cycles with their adjacent positive peaks."""
    down = np.flatnonzero((signal[:-1] >= 0) & (signal[1:] < 0)) + 1
    up = np.flatnonzero((signal[:-1] < 0) & (signal[1:] >= 0)) + 1
    guard = round(fs * guard_s)
    for start, end in zip(down[:-1], down[1:]):
        length = (end - start) / fs
        if start < guard or end > len(signal) - guard or not duration[0] <= length <= duration[1]:
            continue
        previous_up = np.searchsorted(up, start) - 1
        if previous_up < 0 or previous_up + 1 == len(up):
            continue
        central_up = up[previous_up + 1]
        if not start < central_up < end:
            continue
        trough = start + np.argmin(signal[start:central_up])
        positive = central_up + np.argmax(signal[central_up:end])
        prior_positive = up[previous_up] + np.argmax(signal[up[previous_up]:start])
        yield start, int(trough), int(positive), end, int(prior_positive)
