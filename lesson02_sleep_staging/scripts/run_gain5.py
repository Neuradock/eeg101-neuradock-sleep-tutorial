"""Run the five-stage Night 5 classroom comparison with whole-night YASA ×5."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd

from guided_cases import write_guided_cases
from rf_model import infer_npz
from yasa_model import predict, sha256


BASE = Path(__file__).resolve().parents[1]
BASE_REPLAY = BASE / 'data' / 'night05_input.npz'
RECOVERED_REPLAY = BASE / 'data' / 'night05_gain5_recovered.npz'
CASE_PSG_REPLAY = BASE / 'data' / 'guided_case_psg.npz'
DEFAULT_OUTPUT = BASE / 'outputs' / 'gain5'
MODEL_NAMES = {'rf': 'Random Forest', 'yasa': 'YASA ×5'}
GAIN = 5.0
FS = 100
EPOCH_SECONDS = 30


def load_course_replay():
    """Combine the original replay and the saved extension by original epoch ID."""
    with np.load(BASE_REPLAY, allow_pickle=False) as original:
        ids = original['epoch_id']
        waveforms = original['nd_uv']
        existing = original['valid_nd']
        if (original['fs'].item() != FS or not np.array_equal(ids, np.arange(len(ids)))
                or not np.array_equal(original['start_s'], EPOCH_SECONDS * ids)
                or waveforms.shape != (len(ids), EPOCH_SECONDS * FS)
                or existing.shape != ids.shape or existing.dtype != bool):
            raise ValueError('Unexpected base replay sampling or epoch order')
    with np.load(RECOVERED_REPLAY, allow_pickle=False) as extension:
        recovered_ids = extension['epoch_id']
        recovered = extension['nd_uv']
        methods = extension['recovery']
        if (not np.array_equal(recovered_ids, ids[~existing])
                or recovered.shape != (len(recovered_ids), EPOCH_SECONDS * FS)
                or methods.shape != recovered_ids.shape
                or not np.isin(methods, ['continuous_clock_grid', 'observed_samples_rescaled_to_30s']).all()):
            raise ValueError('Recovered epochs do not match the marked gaps in the base replay')
    waveforms[~existing] = recovered
    if not np.isfinite(waveforms).all():
        raise ValueError('Course replay must contain a finite waveform for each epoch')
    recovery = np.full(ids.shape, 'original_replay_unchanged', dtype='U32')
    recovery[~existing] = methods
    return ids, waveforms, recovery


def write_comparison(frame, work):
    from compare import STAGES, plot_confusion, plot_hypnogram, plot_per_stage, scores

    frame['common'] = frame['psg_c4_rail_hits'].eq(0)
    all_epochs = pd.Series(True, index=frame.index)
    summary, by_stage, error_rows, matrices = [], [], [], {}
    for split, mask in (('common', frame['common']), ('all_report_labels', all_epochs)):
        for model in MODEL_NAMES:
            metrics, stage_rows, matrix = scores(frame, model, mask, mask, split)
            summary.append(dict(**metrics, matched=int(matrix.trace())))
            by_stage.extend(dict(split=split, **row) for row in stage_rows)
            if split == 'common':
                matrices[model] = matrix
                pd.DataFrame(matrix, index=STAGES, columns=STAGES).to_csv(
                    work / f'{model}_confusion.csv', index_label='PSG\\Predicted')
                for row, reference in enumerate(STAGES):
                    support = int(matrix[row].sum())
                    for col, predicted in enumerate(STAGES):
                        if row != col and matrix[row, col]:
                            count = int(matrix[row, col])
                            error_rows.append(dict(model=model, psg_ref=reference, predicted=predicted,
                                                   count=count, support=support, fraction=count / support))
    per_stage = pd.DataFrame(by_stage)
    frame.to_csv(work / 'predictions.csv', index=False)
    pd.DataFrame(summary).to_csv(work / 'summary.csv', index=False)
    per_stage.to_csv(work / 'per_stage.csv', index=False)
    pd.DataFrame(error_rows, columns=['model', 'psg_ref', 'predicted', 'count', 'support', 'fraction']).sort_values(
        ['model', 'count'], ascending=[True, False]).to_csv(work / 'errors.csv', index=False)
    plot_hypnogram(frame, work / 'hypnogram.png', model_names=MODEL_NAMES)
    plot_confusion(matrices, work / 'confusion.png', model_names=MODEL_NAMES)
    plot_per_stage(per_stage.loc[per_stage['split'].eq('common')], work / 'per_stage.png', model_names=MODEL_NAMES)
    return pd.DataFrame(summary)


def run(output):
    from compare import STAGES, normalize, read_predictions

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ids, waveform, recovery = load_course_replay()
    frame = pd.read_csv(BASE / 'data' / 'reference.csv')
    if (not np.array_equal(frame['epoch_id'], ids)
            or not np.array_equal(frame['start_s'], EPOCH_SECONDS * ids)):
        raise ValueError('PSG report and replay IDs disagree')
    frame['psg_ref'] = normalize(frame['psg_ref'])
    if not frame['psg_ref'].isin(STAGES).all():
        raise ValueError('Unexpected PSG report sleep stage')
    frame['recovery'] = recovery

    with TemporaryDirectory(prefix='lesson02-gain5-', dir=output.parent) as temp:
        work = Path(temp)
        replay = work / 'replay.npz'
        # All device windows go to both models, and YASA sees a single run.
        np.savez(replay, epoch_id=ids, nd_uv=waveform, fs=np.array(FS),
                 valid_nd=np.ones(ids.shape, dtype=bool), nd_run_start=np.zeros(ids.shape, dtype=bool))
        rf_path, yasa_path = work / 'rf.csv', work / 'yasa.csv'
        print('Running Random Forest on all replay windows', flush=True)
        n_rf = infer_npz(replay, BASE / 'models' / 'rf_model.joblib', rf_path)
        print('Running YASA ×5 on one whole-night sequence', flush=True)
        yasa = predict(replay, yasa_path, work / 'yasa_metadata.json', gain=GAIN)
        if n_rf != len(ids) or len(yasa['runs']) != 1 or yasa['status_counts'].get('scored') != len(ids):
            raise RuntimeError('The models did not score every epoch of the whole-night replay')
        frame = read_predictions(rf_path, 'rf', frame)
        frame = read_predictions(yasa_path, 'yasa', frame)
        if frame[['rf', 'yasa']].isna().any().any():
            raise ValueError('Missing stage labels after matching predictions by epoch ID')

        publication = work / 'results'
        publication.mkdir()
        table = write_comparison(frame, publication)
        write_guided_cases(BASE / 'data', frame, waveform, GAIN, publication / 'cases')
        metadata = dict(source_mode='replay', yasa_gain=GAIN, input_epochs=len(frame),
                        primary_epochs=int(frame['common'].sum()),
                        primary_reference='existing PSG report excluding C4-A1 digital-rail windows',
                        recovery_counts=frame['recovery'].value_counts().to_dict(),
                        base_replay_sha256=sha256(BASE_REPLAY), recovered_replay_sha256=sha256(RECOVERED_REPLAY),
                        case_psg_replay_sha256=sha256(CASE_PSG_REPLAY),
                        yasa=yasa)
        (publication / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        for path in publication.rglob('*'):
            if path.is_file():
                destination = output / path.relative_to(publication)
                destination.parent.mkdir(parents=True, exist_ok=True)
                # Inherit the results folder's permissions instead of the private staging ACL.
                sibling = destination.with_name(f'.{destination.name}.{uuid4().hex}.tmp')
                try:
                    copyfile(path, sibling)
                    sibling.replace(destination)
                finally:
                    sibling.unlink(missing_ok=True)
    print(table[['split', 'model', 'n_compared', 'matched', 'accuracy', 'macro_f1']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.output)
    if args.output.resolve() == DEFAULT_OUTPUT.resolve():
        from report_gain5 import make_gain5_report

        make_gain5_report(DEFAULT_OUTPUT, BASE / 'Lesson02_Results.html')
