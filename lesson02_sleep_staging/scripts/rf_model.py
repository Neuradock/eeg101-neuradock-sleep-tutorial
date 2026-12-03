"""Five-band random forest inference and optional public-data training."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import scipy
from scipy.signal import welch
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


LESSON = Path(__file__).resolve().parents[1]
STAGES = ("W", "N1", "N2", "N3", "R")
BANDS_HZ = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12),
            "sigma": (12, 16), "beta": (16, 30)}
FS = 100
EPOCH_SECONDS = 30
WELCH_SECONDS = 4
CHANNEL = "EEG Fpz-Cz"
TRAIN_SUBJECTS = (0, 4, 8, 16, 33)
TEST_SUBJECTS = (2, 38)
R_AND_K = {"Sleep stage W": 1, "Sleep stage 1": 2, "Sleep stage 2": 3,
           "Sleep stage 3": 4, "Sleep stage 4": 4, "Sleep stage R": 5}
FOREST_OPTIONS = {"n_estimators": 128, "max_depth": 14, "min_samples_leaf": 8,
                  "class_weight": "balanced_subsample", "random_state": 101, "n_jobs": 2}
SOURCE_URL = "https://physionet.org/content/sleep-edfx/1.0.0/sleep-cassette/"


def relative_bandpower(epoch_signal):
    """Return one row of relative Welch power per independent 30-second EEG epoch."""
    epochs = np.asarray(epoch_signal, dtype=np.float64)
    if epochs.ndim != 2 or epochs.shape[1] != FS * EPOCH_SECONDS:
        raise ValueError("Expected shape (n_epochs, 3000) at 100 Hz.")
    if not np.isfinite(epochs).all():
        raise ValueError("Pass only finite epochs to feature extraction.")
    frequencies, psd = welch(epochs, fs=FS, window="hann", nperseg=FS * WELCH_SECONDS,
                             noverlap=FS * WELCH_SECONDS // 2, axis=-1)
    powers = np.column_stack([
        psd[:, (frequencies >= lo) & (frequencies < hi)].sum(axis=1)
        for lo, hi in BANDS_HZ.values()
    ])
    total = powers.sum(axis=1, keepdims=True)
    return np.divide(powers, total, out=np.full_like(powers, np.nan), where=total > 0)


def infer_npz(input_path, model_path, output_path):
    """Use one saved forest and write one row per epoch, excluding bad recordings."""
    model = joblib.load(model_path)
    if set(model.classes_) != set(STAGES) or model.n_features_in_ != len(BANDS_HZ):
        raise ValueError("Model feature count or stage coding does not match the lesson.")
    with np.load(input_path, allow_pickle=False) as data:
        ids = data["epoch_id"]
        signal = data["nd_uv"]
        keep = data["valid_nd"].astype(bool)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or keep.shape != ids.shape:
        raise ValueError("Expected unique epoch IDs and a matching QC mask.")
    if signal.shape != (len(ids), FS * EPOCH_SECONDS):
        raise ValueError("NeuraDock epochs must have 3,000 samples each at 100 Hz.")
    if not np.isfinite(signal[keep]).all():
        raise ValueError("The source marked nonfinite EEG epochs as valid.")
    rows = np.flatnonzero(keep)
    labels = np.full(len(ids), "", dtype="<U2")
    probabilities = np.full((len(ids), len(STAGES)), np.nan)
    if rows.size:
        features = relative_bandpower(signal[rows])
        has_power = np.isfinite(features).all(axis=1)
        rows = rows[has_power]
        features = features[has_power]
        if rows.size:
            scores = model.predict_proba(features)
            labels[rows] = model.classes_[scores.argmax(axis=1)]
            ordering = [model.classes_.tolist().index(stage) for stage in STAGES]
            probabilities[rows] = scores[:, ordering]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch_id", "prediction", *(f"prob_{stage}" for stage in STAGES)])
        for epoch_id, label, scores in zip(ids, labels, probabilities):
            writer.writerow([int(epoch_id), label, *(float(v) if label else "" for v in scores)])
    return int(rows.size)


def _training_table(mne):
    table_path = Path(mne.__file__).parent / "datasets" / "sleep_physionet" / "age_records.csv"
    with table_path.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    return {(int(record["subject"]), record["record type"]): record
            for record in records if record["night"] == "1"}


def _hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha1").hexdigest()


def _public_examples(mne, source, table, subject):
    record = table[subject, "PSG"]
    annotation = table[subject, "Hypnogram"]
    psg, hypnogram = [source / item["fname"] for item in (record, annotation)]
    for file, item in ((psg, record), (hypnogram, annotation)):
        if _hash_file(file) != item["sha"]:
            raise ValueError(f"Sleep-EDF file is inconsistent with the MNE manifest: {file.name}")
    raw = mne.io.read_raw_edf(psg, include=[CHANNEL], preload=True, verbose=False)
    if raw.info["sfreq"] != FS or raw.ch_names != [CHANNEL]:
        raise ValueError(f"Unexpected sample rate or channel in {psg.name}.")
    raw.set_annotations(mne.read_annotations(hypnogram), verbose=False)
    events, _ = mne.events_from_annotations(raw, event_id=R_AND_K,
                                            chunk_duration=EPOCH_SECONDS, verbose=False)
    samples_per_epoch = FS * EPOCH_SECONDS
    start = events[:, 0] - raw.first_samp
    stage = events[:, 2]
    sleep = start[stage != R_AND_K["Sleep stage W"]]
    if not sleep.size:
        raise ValueError(f"No annotated sleep for public subject {subject}.")
    # Match the MNE teaching convention of keeping at most 30 min of outer wake.
    half_hour = FS * 30 * 60
    keep = ((start >= max(0, sleep[0] - half_hour)) & (start <= sleep[-1] + half_hour)
            & (start + samples_per_epoch <= raw.n_times))
    start, stage = start[keep], stage[keep]
    wave = raw.get_data()[0]
    signal = wave[start[:, None] + np.arange(samples_per_epoch)]
    finite = np.isfinite(signal).all(axis=1)
    features = relative_bandpower(signal[finite])
    nonflat = np.isfinite(features).all(axis=1)
    labels = np.asarray(STAGES)[stage[finite][nonflat] - 1]
    metadata = {
        "subject": subject, "night": 1, "n": len(labels),
        "class_counts": {stage: int(np.sum(labels == stage)) for stage in STAGES},
        "files_sha1": {psg.name: record["sha"], hypnogram.name: annotation["sha"]},
    }
    return features[nonflat], labels, metadata


def train_from_sleep_edf(source, model_path, manifest_path):
    """Rebuild the provided model from separately downloaded public EDF pairs."""
    import mne

    table = _training_table(mne)
    samples = {}
    sources = {}
    for split, subjects in (("train", TRAIN_SUBJECTS), ("test", TEST_SUBJECTS)):
        examples = [_public_examples(mne, Path(source), table, subject) for subject in subjects]
        samples[split] = np.concatenate([row[0] for row in examples]), np.concatenate([row[1] for row in examples])
        sources[split] = [row[2] for row in examples]
    forest = RandomForestClassifier(**FOREST_OPTIONS)
    forest.fit(*samples["train"])
    if set(forest.classes_) != set(STAGES):
        raise ValueError("Train split failed to cover all five sleep stages.")
    x_test, y_test = samples["test"]
    prediction = forest.predict(x_test)
    model = Path(model_path)
    model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(forest, model, compress=3)
    with model.open("rb") as stream:
        file_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "source": "PhysioNet Sleep-EDF Database Expanded v1.0.0, sleep cassette subset",
        "source_url": SOURCE_URL,
        "reference_tutorial": "https://mne.tools/stable/auto_tutorials/clinical/60_sleep.html",
        "training_channel": CHANNEL,
        "fs_hz": FS,
        "epoch_seconds": EPOCH_SECONDS,
        "welch": {"window": "Hann", "seconds": WELCH_SECONDS, "overlap_fraction": 0.5},
        "bands_hz_half_open": BANDS_HZ,
        "normalization": "Each band's power divided by total from 0.5 through <30 Hz",
        "score_mapping": {name: STAGES[code - 1] for name, code in R_AND_K.items()},
        "excluded": "Movement, unknown, nonfinite and zero-power epochs; >30 min outer wake",
        "estimator": {"type": "RandomForestClassifier", **FOREST_OPTIONS},
        "splits_by_public_subject": sources,
        "split_sizes": {split: len(split_samples[1]) for split, split_samples in samples.items()},
        "test_accuracy_public_sleep_edf": accuracy_score(y_test, prediction),
        "test_classification_report": classification_report(y_test, prediction, labels=STAGES,
                                                            output_dict=True, zero_division=0),
        "test_confusion_matrix_labels": STAGES,
        "test_confusion_matrix_rows_reference": confusion_matrix(y_test, prediction, labels=STAGES).tolist(),
        "model_sha256": file_sha256,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "mne": mne.__version__,
                     "scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
    }
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    infer = commands.add_parser("predict", help="Run the saved model on aligned NeuraDock epochs")
    infer.add_argument("--input", type=Path, default=LESSON / "data" / "night05_input.npz")
    infer.add_argument("--model", type=Path, default=LESSON / "models" / "rf_model.joblib")
    infer.add_argument("--output", type=Path, default=LESSON / "outputs" / "rf_predictions.csv")
    train = commands.add_parser("train", help="Rebuild the model from downloaded Sleep-EDF pairs")
    train.add_argument("--sleep-edf", type=Path, required=True)
    train.add_argument("--model", type=Path, default=LESSON / "models" / "rf_model.joblib")
    train.add_argument("--manifest", type=Path, default=LESSON / "models" / "rf_training.json")
    args = parser.parse_args()
    if args.command == "predict":
        count = infer_npz(args.input, args.model, args.output)
        print(f"Wrote {count} RF stage predictions to {args.output}.")
    else:
        result = train_from_sleep_edf(args.sleep_edf, args.model, args.manifest)
        print(f"Sleep-EDF epochs: {result['split_sizes']} (split by subject)")
        print(f"Public holdout accuracy: {result['test_accuracy_public_sleep_edf']:.1%}")


if __name__ == "__main__":
    main()
