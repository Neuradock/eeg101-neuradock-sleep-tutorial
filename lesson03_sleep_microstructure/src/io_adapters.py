"""Rebuild and load the verified Night 5 EDF/report/legacy text replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

from .recording_io import (build_nd_cache, common_grid_resample, edf_window, nd_window,
                           open_nd_cache, quality_metrics, read_edf_header, script_json, sha256)


ROOT = Path(__file__).resolve().parents[1]
FS = 100
EPOCH_SECONDS = 30
STAGES = ('W', 'N1', 'N2', 'N3', 'R')
PSG_LABELS = ['EEG C4-A1', 'EEG F4-A1']
CHANNELS = ('ND_half', 'PSG_C4', 'PSG_F4')
UNITS = {'ND_half': 'export units', 'PSG_C4': 'uV', 'PSG_F4': 'uV'}
CONFIG = ROOT / 'configs/analysis_config.yaml'


def read_config(path=CONFIG):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def location(path):
    return (ROOT / path).resolve()


def build_replay(config_path=CONFIG, *, edf=None, nd=None, report_path=None, cache_dir=None):
    """Build from raw sources while preserving packet gaps, calibration and label provenance."""
    cfg = read_config(config_path)['inputs']
    originals = cfg['source_files']
    edf = Path(edf) if edf else location(originals['edf'])
    nd = Path(nd) if nd else location(originals['nd'])
    report_path = Path(report_path) if report_path else location(originals['report'])
    cache_dir = Path(cache_dir) if cache_dir else location(originals['nd_cache'])
    report = json.loads(script_json(report_path.read_text(encoding='utf-8'), 'meta'))
    n = int(report['ne'])
    labels = report['epochs']
    durations = n * EPOCH_SECONDS
    if set(labels['psg']) - set(STAGES) or len(labels['psg']) != n:
        raise ValueError('Unrecognized epoch stage list in this report')
    if any(len(report[mark]) != durations for mark in ['qbad', 'onebad']):
        raise ValueError('The report QC masks do not cover the full 30-second grid')
    sync = json.loads(location(cfg['report_time_map']).read_text(encoding='utf-8-sig'))
    a, b = sync['edf_seconds_at_atlas_zero'], sync['edf_seconds_per_atlas_second']
    info = read_edf_header(edf)
    if any(info['units'][info['labels'].index(name)] != 'uV' for name in PSG_LABELS):
        raise ValueError('Expected PSG physical units of uV')
    if not (cache_dir / 'cache.json').is_file():
        build_nd_cache(nd, cache_dir)
    cache = open_nd_cache(cache_dir, nd)
    nd_nominal_end = float(cache['host'][-1]) + .020
    native_t, native_c4, _ = edf_window(edf, info, a - .01, a + b * durations + 1, [PSG_LABELS[0]])
    start_sample = np.searchsorted(native_t, a + b * np.arange(n) * EPOCH_SECONDS)
    if start_sample[-1] + EPOCH_SECONDS * 200 > len(native_t):
        raise ValueError('Incomplete final 200 Hz epoch for the separate high-frequency demonstration')

    result = {name: np.full((n, EPOCH_SECONDS * FS), np.nan, dtype=np.float32) for name in CHANNELS}
    rows = []
    nd_last_origin = None
    for i in range(n):
        start, stop = EPOCH_SECONDS * i, EPOCH_SECONDS * (i + 1)
        grid = start + np.arange(EPOCH_SECONDS * FS) / FS
        lo, hi = start - 2, stop + 2
        pt, pv, pr = edf_window(edf, info, a + b * lo, a + b * hi, PSG_LABELS)
        pt = (pt - a) / b
        central = (pt >= start) & (pt < stop)
        result['PSG_C4'][i], result['PSG_F4'][i] = common_grid_resample(pv, pt, grid, 200, b)
        rails = np.sum(pr[:, central], axis=1)
        pq = quality_metrics(pv[:, central], 200)
        nd_reason, nd_origin, nd_residual, nd_step = '', None, None, None
        try:
            nt, nv, timing = nd_window(cache, max(0, lo), min(hi, nd_nominal_end))
            central_nd = (nt >= start) & (nt < stop)
            if central_nd.sum() < EPOCH_SECONDS * 250 - 1 or not np.isfinite(nv).all():
                raise ValueError('incomplete or nonfinite central window')
            nd_half = (nv[0] - nv[1]) / 2
            qq = quality_metrics(np.vstack([nv[:, central_nd], nd_half[central_nd]]), 250)
            if any(q['longest_identical_run_s'] >= .5 or q['standard_deviation'] < 1e-8 for q in qq):
                raise ValueError('flat or repeated-value run')
            result['ND_half'][i] = common_grid_resample(nd_half[None, :], nt, grid, 250)[0]
            nd_origin = timing['local_host_clock_anchor_atlas_s'] - timing['first_sample_clock_index'] / 250
            nd_residual = timing['host_counter_residual_range_s']
            nd_step = max(q['max_step_over_robust_step_scale'] for q in qq)
        except ValueError as error:
            nd_reason = str(error)
        hard_break = nd_last_origin is None or nd_origin is None or abs(nd_origin - nd_last_origin) > .020
        nd_last_origin = nd_origin
        rows.append(dict(epoch_id=i, start_s=start, stage=labels['psg'][i],
                         psg_manual=int(labels['p_man'][i]), psg_ref_noise=int(labels['p_noise'][i]),
                         psg_c4_rails=int(rails[0]), psg_f4_rails=int(rails[1]),
                         psg_c4_flat=int(pq[0]['longest_identical_run_s'] >= .5),
                         psg_f4_flat=int(pq[1]['longest_identical_run_s'] >= .5),
                         nd_report_both_bad_s=report['qbad'][start:stop].count('1'),
                         nd_report_onebad_s=report['onebad'][start:stop].count('1'),
                         nd_integrity_ok=int(not nd_reason), nd_break_before=int(hard_break),
                         nd_exclusion_reason=nd_reason, nd_timing_residual_s=nd_residual, nd_step_ratio=nd_step))

    replay, epochs, manifest = [location(cfg[key]) for key in ['replay', 'epochs', 'manifest']]
    replay.parent.mkdir(parents=True, exist_ok=True)
    nonequal = {k: int(np.isfinite(v).all(axis=1).sum()) for k, v in result.items()}
    np.savez_compressed(replay, fs=np.int64(FS), **result, native_psg_c4=native_c4[0].astype(np.float32),
                        native_psg_epoch_start_sample=start_sample, native_psg_fs=np.int64(200))
    pd.DataFrame(rows).to_csv(epochs, index=False, lineterminator='\n')
    data = dict(mode='replay', source_type='one local simultaneous recording', n_epochs=n,
                epoch_seconds=EPOCH_SECONDS, units=UNITS, time_map=sync,
                original_files={k: dict(sha256=sha256(p), bytes=p.stat().st_size)
                                for k, p in [('edf', edf), ('nd', nd), ('report', report_path)]},
                aligned_npz_sha256=sha256(replay), epochs_csv_sha256=sha256(epochs),
                finite_windows=nonequal, raw_nd_host_extent_seconds=nd_nominal_end,
                nd_export_rows=int(cache['status']['valid_rows']),
                source_psg_duration_s=info['duration_s'],
                source_psg_prefilter={label: info['prefilter'][info['labels'].index(label)] for label in PSG_LABELS},
                source_channel_order={'PSG': PSG_LABELS, 'NeuraDock': ['raw0', 'raw1']},
                aligned_sample_rate_hz=FS, native_psg_fs_hz=200, native_nd_fs_hz=250,
                reference='PSG report rule-based stage labels; one report-marked manual adjustment; no separate independent full-night scoring',
                native_epoch_boundary='Use the first raw 200 Hz sample on or after each mapped report start, then the nominal 6000-sample native interval; adjacent rounded boundaries can overlap by one raw sample.',
                processing='Kaiser FIR at 1000 Hz, 40 Hz cutoff; fractional interpolation on an unbroken source segment; no gap filling or ND gain multiplier')
    manifest.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return data


def _epoch_csv_matches_manifest(path, expected):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() == expected:
        return True
    # Git stores LF; older manifests may record the original Windows CRLF bytes.
    lf_contents = contents.replace(b'\r\n', b'\n')
    alternate = lf_contents if contents != lf_contents else lf_contents.replace(b'\n', b'\r\n')
    return hashlib.sha256(alternate).hexdigest() == expected


def load_context(config_path=CONFIG, *, output=None, verify_hash=True):
    config_path = Path(config_path).resolve()
    config = read_config(config_path)
    cfg = config['inputs']
    replay, table, manifest = [location(cfg[key]) for key in ['replay', 'epochs', 'manifest']]
    provenance = json.loads(manifest.read_text(encoding='utf-8'))
    if verify_hash and (
        sha256(replay) != provenance['aligned_npz_sha256']
        or not _epoch_csv_matches_manifest(table, provenance['epochs_csv_sha256'])
    ):
        raise ValueError('Replay or stage CSV does not match the source manifest')
    epochs = pd.read_csv(table)
    if not np.array_equal(epochs['epoch_id'], np.arange(len(epochs))) or not np.array_equal(epochs['start_s'], EPOCH_SECONDS * epochs['epoch_id']):
        raise ValueError('Stage rows must be ordered 30-second epochs')
    if not epochs['stage'].isin(STAGES).all():
        raise ValueError('Unrecognized stage in epoch CSV')
    with np.load(replay, allow_pickle=False) as data:
        fs = int(data['fs'])
        arrays = {c: data[c] for c in CHANNELS}
        if fs != FS or any(x.shape != (len(epochs), EPOCH_SECONDS * fs) for x in arrays.values()):
            raise ValueError('Signals must be on the audited 100 Hz report grid')
        native = dict(signal=data['native_psg_c4'], fs=int(data['native_psg_fs']),
                      epoch_start_sample=data['native_psg_epoch_start_sample']) if 'native_psg_c4' in data else None

    quality = config.get('quality', {})
    chosen = {c: np.isfinite(x).all(axis=1) for c, x in arrays.items()}
    chosen['ND_half'] &= epochs['nd_integrity_ok'].eq(1).to_numpy()
    for key, column in [('exclude_nd_report_both_bad', 'nd_report_both_bad_s'), ('exclude_nd_report_onebad', 'nd_report_onebad_s')]:
        if quality.get(key, True):
            chosen['ND_half'] &= epochs[column].eq(0).to_numpy()
    if quality.get('exclude_nd_abrupt_step', False):
        chosen['ND_half'] &= epochs['nd_step_ratio'].le(quality.get('nd_step_review_threshold', 40)).to_numpy()
    for c, suffix in [('PSG_C4','c4'), ('PSG_F4','f4')]:
        chosen[c] &= epochs[f'psg_{suffix}_flat'].eq(0).to_numpy()
        if quality.get('exclude_psg_reference_noise', True):
            chosen[c] &= epochs['psg_ref_noise'].eq(0).to_numpy()
        if quality.get('exclude_psg_rails', True):
            chosen[c] &= epochs[f'psg_{suffix}_rails'].eq(0).to_numpy()
    breaks = {c: np.r_[True, np.zeros(len(epochs)-1, dtype=bool)] for c in CHANNELS}
    breaks['ND_half'] |= epochs['nd_break_before'].eq(1).to_numpy()
    base = Path(output).resolve() if output else ROOT / 'outputs'
    figures, tables, reports = (base / folder for folder in ['figures', 'tables', 'report'])
    for folder in [base, figures, tables, reports]:
        folder.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(fs=fs, epoch_stage=epochs['stage'].to_numpy(dtype='U2'), epoch_length_s=EPOCH_SECONDS,
                           epoch_start_s=epochs['start_s'].to_numpy(float), signals={k:v.ravel() for k,v in arrays.items()},
                           units=UNITS, usable=chosen, break_before=breaks, native_psg=native,
                           config=config, config_hash=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                           output=base, figures=figures, tables=tables, reports=reports, epochs=epochs, provenance=provenance)


def runs(ctx, channel, stages):
    """Yield half-open whole-epoch runs, never bridging a rejected epoch or clock break."""
    if isinstance(stages, str):
        stages = [stages]
    ids = np.flatnonzero(ctx.usable[channel] & np.isin(ctx.epoch_stage, stages))
    if not ids.size:
        return
    cut = np.flatnonzero((np.diff(ids) != 1) | ctx.break_before[channel][ids[1:]]) + 1
    for group in np.split(ids, cut):
        yield int(group[0]), int(group[-1] + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--edf', type=Path)
    parser.add_argument('--nd', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--nd-cache', type=Path)
    args = parser.parse_args()
    data = build_replay(args.config, edf=args.edf, nd=args.nd, report_path=args.report, cache_dir=args.nd_cache)
    print(json.dumps({key:data[key] for key in ['n_epochs','finite_windows','aligned_npz_sha256']}, indent=2))


if __name__ == '__main__':
    main()
