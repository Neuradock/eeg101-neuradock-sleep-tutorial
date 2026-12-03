"""Run YASA's bundled EEG-only classifier on aligned NeuraDock replay epochs."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd


SAMPLE_RATE = 100
EPOCH_SECONDS = 30
MINIMUM_RUN_EPOCHS = 10  # YASA recommends at least 5 minutes of data.
STAGES = ["W", "N1", "N2", "N3", "R"]
STAGE_ALIAS = {"WAKE": "W", "REM": "R"}
ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def contiguous_runs(epoch_id, valid, run_start):
    indices = np.flatnonzero(valid)
    breaks = np.flatnonzero((np.diff(epoch_id[indices]) != 1) | run_start[indices[1:]]) + 1
    return [run for run in np.split(indices, breaks) if run.size]


def predict(input_path, output_path, metadata_path, *, gain=1.0):
    import mne
    from sklearn.exceptions import InconsistentVersionWarning
    import yasa

    if not np.isfinite(gain) or gain <= 0:
        raise ValueError('Gain must be finite and positive')
    with np.load(input_path, allow_pickle=False) as replay:
        epoch_id = replay["epoch_id"]
        nd_uv = replay["nd_uv"]
        valid_nd = replay["valid_nd"]
        run_start = replay["nd_run_start"]
        fs = float(replay["fs"])
    if epoch_id.ndim != 1 or not np.issubdtype(epoch_id.dtype, np.integer):
        raise ValueError("epoch_id must be an array of integer epoch identifiers")
    if np.any(np.diff(epoch_id) <= 0):
        raise ValueError("epoch_id must be strictly increasing")
    if fs != SAMPLE_RATE or nd_uv.shape != (len(epoch_id), SAMPLE_RATE * EPOCH_SECONDS):
        raise ValueError("nd_uv must contain 3000 samples per 30-second epoch at 100 Hz")
    if valid_nd.shape != epoch_id.shape or valid_nd.dtype.kind != "b":
        raise ValueError("valid_nd must be a boolean array with one value per epoch")
    if run_start.shape != epoch_id.shape or run_start.dtype.kind != "b":
        raise ValueError("nd_run_start must be a boolean array with one value per epoch")
    if np.any(valid_nd & ~np.isfinite(nd_uv).all(axis=1)):
        raise ValueError("All valid_nd epochs must have finite signal samples")

    model_dir = Path(yasa.__file__).resolve().parent / "classifiers"
    model_files = sorted(model_dir.glob("clf_eeg_lgb_*.joblib"))
    if not model_files:
        raise FileNotFoundError(f"No bundled YASA EEG-only LightGBM model in {model_dir}")
    model_path = model_files[-1]

    status = np.full(len(epoch_id), "invalid_nd", dtype=object)
    labels = np.full(len(epoch_id), "", dtype=object)
    probabilities = np.full((len(epoch_id), len(STAGES)), np.nan)
    run_info = []
    inference_warnings = set()
    info = mne.create_info(["ND_difference_half"], SAMPLE_RATE, ["eeg"])
    for run in contiguous_runs(epoch_id, valid_nd, run_start):
        sufficient = run.size >= MINIMUM_RUN_EPOCHS
        run_status = "scored" if sufficient else "short_contiguous_run"
        status[run] = run_status
        run_info.append({
            "first_epoch_id": int(epoch_id[run[0]]),
            "last_epoch_id_inclusive": int(epoch_id[run[-1]]),
            "epochs": int(run.size),
            "status": run_status,
        })
        if not sufficient:
            continue
        # RawArray accepts volts. YASA internally converts the EEG back to µV.
        waveform_uv = nd_uv[run].reshape(1, -1).astype(float)
        raw = mne.io.RawArray(waveform_uv * gain * 1e-6, info, verbose=False)
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always", InconsistentVersionWarning)
            hypno = yasa.SleepStaging(raw, eeg_name="ND_difference_half").predict(
                path_to_model=str(model_path)
            )
        inference_warnings.update(str(notice.message) for notice in notices)
        run_labels = np.asarray([STAGE_ALIAS.get(s, s) for s in hypno.hypno], dtype=object)
        run_probabilities = hypno.proba.rename(columns=STAGE_ALIAS)[STAGES].to_numpy()
        if run_labels.shape != run.shape or not set(run_labels).issubset(STAGES):
            raise ValueError("YASA returned unexpected stage labels or a mismatched epoch count")
        if not np.isfinite(run_probabilities).all() or not np.allclose(run_probabilities.sum(axis=1), 1):
            raise ValueError("YASA returned invalid class probabilities")
        labels[run] = run_labels
        probabilities[run] = run_probabilities

    data = pd.DataFrame(probabilities, columns=[f"prob_{stage}" for stage in STAGES])
    data.insert(0, "prediction", labels)
    data.insert(0, "epoch_id", epoch_id)
    data["status"] = status
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False, float_format="%.8f")

    metadata = {
        "source_mode": "replay",
        "algorithm": "YASA SleepStaging, bundled EEG-only LightGBM classifier",
        "algorithm_reference": "https://doi.org/10.7554/eLife.70092",
        "package_versions": {name: version(name) for name in (
            "yasa", "lightgbm", "mne", "pandas", "numpy", "scipy", "scikit-learn", "antropy", "joblib"
        )},
        "model_file": model_path.name,
        "model_sha256": sha256(model_path),
        "inference_warnings": sorted(inference_warnings),
        "input_file": input_path.name,
        "input_sha256": sha256(input_path),
        "sample_rate_hz": SAMPLE_RATE,
        "epoch_seconds": EPOCH_SECONDS,
        "signal": "NeuraDock (raw0 - raw1) / 2; nominal microvolts from the export scale",
        "amplitude_multiplier": gain,
        "gain_application": "A common multiplier on both raw channels is equivalent to multiplying their aligned half-difference, using the same integrity gates and time grid.",
        "minimum_contiguous_run_epochs": MINIMUM_RUN_EPOCHS,
        "run_boundary": "Skipped or invalid epoch, or a replay origin discontinuity marked by nd_run_start",
        "epochs": int(len(epoch_id)),
        "status_counts": dict(Counter(status)),
        "stage_counts": dict(Counter(labels[status == "scored"])),
        "runs": run_info,
        "interpretation": (
            "Versioned PSG-trained model applied to a two-sensor difference signal as offline EEG only. "
            "The electrodes, reference, and independent gain calibration are unverified. "
            "Each contiguous run supplies its own temporal context and feature normalization. "
            "Short runs and run boundaries may be especially sensitive to context. "
            "Model probabilities do not quantify accuracy under this channel transfer."
        ),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "night05_input.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "yasa_predictions.csv")
    parser.add_argument("--metadata", type=Path, default=ROOT / "outputs" / "yasa_metadata.json")
    args = parser.parse_args()
    result = predict(args.input, args.output, args.metadata)
    print(f"{result['model_file']}: {result['status_counts']}")
    for message in result["inference_warnings"]:
        print(f"Inference warning: {message}")


if __name__ == "__main__":
    main()
