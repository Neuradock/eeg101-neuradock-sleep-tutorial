"""Read the historical two-signal NeuraDock export and calibrated PSG. Adapted from this course's existing source parser (MIT)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy import signal

PSG_LABELS = ['EEG C4-A1', 'EOG LOC-A2']
def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def script_json(text, name):
    m = re.search(r'<script[^>]+id="' + name + r'"[^>]*>(.*?)</script>', text, re.S)
    if m is None:
        raise ValueError('Required source-report section missing: ' + name)
    return m.group(1).strip()


def read_edf_header(path):
    """Ordinary continuous EDF calibration; omit patient/date/identity fields."""
    with Path(path).open('rb') as handle:
        fixed = handle.read(256)
        if fixed[:8].strip() != b'0' or b'EDF+D' in fixed[192:236]:
            raise ValueError('This extractor requires continuous 16-bit EDF')
        n = int(fixed[252:256]); hb = int(fixed[184:192])
        nr = int(fixed[236:244]); duration = float(fixed[244:252])
        body = handle.read(hb - 256)
    fields = {}; offset = 0
    for key, width in [('labels', 16), ('transducer', 80), ('units', 8),
                       ('pmin', 8), ('pmax', 8), ('dmin', 8), ('dmax', 8),
                       ('prefilter', 80), ('spr', 8), ('reserved', 32)]:
        fields[key] = [body[offset + i * width:offset + (i + 1) * width]
                       .decode('ascii', errors='replace').strip() for i in range(n)]
        offset += n * width
    spr = np.asarray(fields['spr'], dtype=int)
    available, rem = divmod(Path(path).stat().st_size - hb, 2 * int(spr.sum()))
    if rem or duration <= 0 or nr not in [-1, available]:
        raise ValueError('EDF payload/record-count mismatch')
    fields.update(header_bytes=hb, records=available, record_duration=duration,
                  samples_per_record=spr, duration_s=available * duration)
    return fields


def edf_window(path, info, start, stop, labels=PSG_LABELS):
    indexes = [info['labels'].index(label) for label in labels]
    spr = info['samples_per_record']; rate = spr[indexes[0]] / info['record_duration']
    if rate != 200 or any(spr[i] / info['record_duration'] != rate for i in indexes):
        raise ValueError('Selected native PSG channels must all be 200 Hz')
    if start < 0 or stop > info['duration_s']:
        raise ValueError('Padded EDF window outside recording')
    first = int(np.ceil(start * rate - 1e-8)); end = int(np.ceil(stop * rate - 1e-8))
    r0 = first // spr[indexes[0]]; r1 = (end + spr[indexes[0]] - 1) // spr[indexes[0]]
    offsets = np.r_[0, np.cumsum(spr)]
    mapped = np.memmap(path, dtype='<i2', mode='r', offset=info['header_bytes'],
                       shape=(info['records'], int(spr.sum())))
    lo = first - r0 * spr[indexes[0]]; hi = lo + end - first
    raw = []; rail = []
    for i in indexes:
        d = np.asarray(mapped[r0:r1, offsets[i]:offsets[i + 1]]).reshape(-1)[lo:hi].astype(float)
        dmin, dmax = float(info['dmin'][i]), float(info['dmax'][i])
        pmin, pmax = float(info['pmin'][i]), float(info['pmax'][i])
        if dmax <= dmin:
            raise ValueError('Invalid EDF calibration')
        raw.append((d - dmin) * (pmax - pmin) / (dmax - dmin) + pmin)
        rail.append((d <= dmin) | (d >= dmax))
    del mapped
    return np.arange(first, end) / rate, np.stack(raw), np.stack(rail)


def open_nd_cache(cache, source):
    """Read an existing local cache; never change that cache or the originals."""
    status = json.loads((cache / 'cache.json').read_text(encoding='utf8'))
    if status['source_bytes'] != source.stat().st_size:
        raise ValueError('ND cache source-size mismatch; rebuild from the correct original')
    shape = status['rows_allocated']; n = status['valid_rows']
    return dict(status=status,
        host=np.memmap(cache / 'packet_host_time.f64', dtype='float64', mode='r', shape=(shape,))[:n],
        counter=np.memmap(cache / 'packet_sample_counter.i64', dtype='int64', mode='r', shape=(shape,))[:n],
        values=np.memmap(cache / 'nd_values.f32', dtype='float32', mode='r', shape=(shape, 5, 2)))


def build_nd_cache(source, cache):
    """Local reusable cache. An 8-bit counter is not an experiment marker.

    Counts are unwrapped modulo 256, with host timestamps retained separately.
    A loss of a complete 256-packet cycle cannot be excluded from the counter
    alone; host-versus-counter residuals are therefore also checked per block.
    """
    cache.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as handle:
        rows = 1 + sum(chunk.count(b'\n') for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''))
    values = np.memmap(cache / 'nd_values.f32', dtype='float32', mode='w+', shape=(rows, 5, 2))
    host = np.memmap(cache / 'packet_host_time.f64', dtype='float64', mode='w+', shape=(rows,))
    counters = np.memmap(cache / 'packet_sample_counter.i64', dtype='int64', mode='w+', shape=(rows,))
    previous_tod = previous_seq = origin = None; day = 0; counter = 0; n = 0
    with source.open(encoding='utf8') as handle:
        for line in handle:
            fields = line.rstrip().split(',')
            if len(fields) != 47:
                raise ValueError('ND row must contain 47 exported fields')
            h, m, s = fields[0].split(':'); tod = 3600 * int(h) + 60 * int(m) + float(s)
            seq = int(float(fields[1]))
            if previous_tod is not None and previous_tod - tod > 43200:
                day += 86400
            if origin is None:
                origin = tod
            if previous_seq is not None:
                counter += ((seq - previous_seq) % 256) * 5
            values[n] = [[float(fields[2 + j * 8]), float(fields[3 + j * 8])] for j in range(5)]
            host[n] = day + tod - origin; counters[n] = counter
            previous_tod, previous_seq = tod, seq; n += 1
    for x in [values, host, counters]:
        x.flush()
    (cache / 'cache.json').write_text(json.dumps(dict(rows_allocated=rows, valid_rows=n,
        source_bytes=source.stat().st_size, nominal_fs=250, interpolated_samples=0)), encoding='utf8')


def nd_window(cache, start, stop):
    host, counter = cache['host'], cache['counter']
    # Generous search margin accommodates local out-of-order host arrivals;
    # expanded sample order always follows the original file and counter.
    left = max(0, int(np.searchsorted(host, start - 2)) - 100)
    right = min(len(host), int(np.searchsorted(host, stop + 2)) + 100)
    h = np.asarray(host[left:right]); c = np.asarray(counter[left:right])
    indexes = (c[:, None] + np.arange(5)).reshape(-1)
    arrivals = (h[:, None] + np.arange(5) / 250).reshape(-1)
    raw = np.asarray(cache['values'][left:right]).reshape(-1, 2).T
    # Do not mask individual samples by jittered arrival times: doing so can
    # remove a few boundary samples from otherwise continuous packets. Recover
    # the local sample clock first, then select a contiguous clock interval.
    offset_all = (indexes - indexes[0]) / 250
    global_anchor = float(np.median(arrivals - offset_all))
    for _ in range(2):
        rebuilt = global_anchor + offset_all
        keep = (rebuilt >= start) & (rebuilt < stop)
        if not np.any(keep):
            raise ValueError('No ND source samples in requested padded window')
        global_anchor = float(np.median(arrivals[keep] - offset_all[keep]))
    rebuilt = global_anchor + offset_all
    keep = (rebuilt >= start) & (rebuilt < stop)
    indexes, arrivals, raw = indexes[keep], arrivals[keep], raw[:, keep].copy()
    if not len(indexes) or np.any(np.diff(indexes) != 1):
        raise ValueError('ND sample-counter discontinuity in padded extraction')
    offset = (indexes - indexes[0]) / 250
    anchor = float(global_anchor + offset_all[keep][0])
    residual = arrivals - offset - anchor
    if np.ptp(residual) > .25:
        raise ValueError('ND host/counter clock disagreement exceeds 250 ms')
    return anchor + offset, raw, dict(sample_count=len(indexes),
        first_sample_clock_index=int(indexes[0]), last_sample_clock_index=int(indexes[-1]),
        local_host_clock_anchor_atlas_s=anchor,
        host_counter_residual_mad_s=float(np.median(abs(residual))),
        host_counter_residual_range_s=float(np.ptp(residual)),
        nonmonotonic_host_sample_steps=int(np.sum(np.diff(arrivals) <= 0)),
        counter_discontinuities=0)


def quality_metrics(x, fs):
    """Unit-neutral native-signal diagnostics, not physiological classifiers."""
    results = []
    for y in x:
        diff = np.diff(y)
        mad = np.median(abs(diff - np.median(diff)))
        equal = np.r_[False, diff == 0, False]
        edges = np.flatnonzero(np.diff(equal.astype(int)))
        longest = int(max((b - a + 1 for a, b in zip(edges[::2], edges[1::2])), default=1))
        results.append(dict(peak_to_peak=float(np.ptp(y)), standard_deviation=float(np.std(y)),
            longest_identical_run_s=longest / fs,
            max_step_over_robust_step_scale=float(np.max(abs(diff)) / max(1.4826 * mad, 1e-12))))
    return results


def common_grid_resample(x, native_t, grid, source_rate, atlas_rate=1.0):
    """Anti-alias first, then resolve fractional sample phase on a dense grid.

    A common 1000-Hz intermediate uses a 401-tap Kaiser FIR (40-Hz cutoff),
    retaining real context beyond the published 60 seconds. The last linear
    interpolation is fractional-phase resampling of already continuous data;
    it never bridges a missing native sample or a disconnected report epoch.
    """
    up = 1000 // source_rate
    taps = signal.firwin(401, 40, fs=1000, window=('kaiser', 8.6))
    y = signal.resample_poly(x, up, 1, axis=-1, window=taps)
    dense_t = native_t[0] + np.arange(y.shape[-1]) / (1000 * atlas_rate)
    if grid[0] < dense_t[0] or grid[-1] > dense_t[-1]:
        raise ValueError('Target grid exceeds continuous source coverage')
    return np.stack([np.interp(grid, dense_t, row) for row in y]).astype(np.float32)
