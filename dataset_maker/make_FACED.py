import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly


FACED_LABELS = {
    1: "anger",
    2: "anger",
    3: "anger",
    4: "disgust",
    5: "disgust",
    6: "disgust",
    7: "fear",
    8: "fear",
    9: "fear",
    10: "sadness",
    11: "sadness",
    12: "sadness",
    13: "neutral",
    14: "neutral",
    15: "neutral",
    16: "neutral",
    17: "amusement",
    18: "amusement",
    19: "amusement",
    20: "inspiration",
    21: "inspiration",
    22: "inspiration",
    23: "joy",
    24: "joy",
    25: "joy",
    26: "tenderness",
    27: "tenderness",
    28: "tenderness",
}

EMOTION_TO_INDEX = {
    "anger": 0,
    "disgust": 1,
    "fear": 2,
    "sadness": 3,
    "neutral": 4,
    "amusement": 5,
    "inspiration": 6,
    "joy": 7,
    "tenderness": 8,
}

# The released processed files are aligned to the second cohort order.
# HEOR/HEOL correspond to the right/left mastoids, so we rename them to A2/A1
# to match LaBraM's standard_1020 indexing.
LABRAM_FACED_CH_NAMES = [
    "FP1",
    "FP2",
    "FZ",
    "F3",
    "F4",
    "F7",
    "F8",
    "FC1",
    "FC2",
    "FC5",
    "FC6",
    "CZ",
    "C3",
    "C4",
    "T7",
    "T8",
    "CP1",
    "CP2",
    "CP5",
    "CP6",
    "PZ",
    "P3",
    "P4",
    "P7",
    "P8",
    "PO3",
    "PO4",
    "OZ",
    "O1",
    "O2",
    "A2",
    "A1",
]


def get_args():
    parser = argparse.ArgumentParser("Prepare FACED windows for LaBraM fine-tuning")
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing FACED subject files such as sub000.pkl",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where FACED windows, metadata, and folds will be written",
    )
    parser.add_argument("--source_sfreq", type=int, default=250)
    parser.add_argument("--target_sfreq", type=int, default=200)
    parser.add_argument("--window_seconds", type=float, default=8.0)
    parser.add_argument("--stride_seconds", type=float, default=4.0)
    parser.add_argument("--n_folds", type=int, default=10)
    parser.add_argument("--split_seed", type=int, default=2024)
    return parser.parse_args()


def split_subjects(subject_ids, n_folds, seed):
    rng = np.random.default_rng(seed)
    shuffled = list(subject_ids)
    rng.shuffle(shuffled)
    folds = np.array_split(np.array(shuffled, dtype=object), n_folds)
    return [[str(subject) for subject in fold.tolist()] for fold in folds]


def main():
    args = get_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    windows_dir = output_dir / "windows"
    windows_dir.mkdir(parents=True, exist_ok=True)

    subject_paths = sorted(input_dir.glob("sub*.pkl"))
    if not subject_paths:
        raise FileNotFoundError(f"No subject pickle files found in {input_dir}")

    window_size = int(round(args.window_seconds * args.target_sfreq))
    stride_size = int(round(args.stride_seconds * args.target_sfreq))
    if window_size <= 0 or stride_size <= 0:
        raise ValueError("window_seconds and stride_seconds must be positive")

    metadata_rows = []
    subject_ids = []

    for subject_path in subject_paths:
        subject_id = subject_path.stem
        subject_ids.append(subject_id)
        print(f"processing {subject_id}")

        with subject_path.open("rb") as handle:
            subject_trials = pickle.load(handle)

        subject_trials = np.asarray(subject_trials)
        if subject_trials.shape != (28, 32, 7500):
            raise ValueError(
                f"Unexpected FACED shape for {subject_path.name}: {subject_trials.shape}"
            )

        subject_trials = resample_poly(
            subject_trials,
            up=args.target_sfreq,
            down=args.source_sfreq,
            axis=-1,
        ).astype(np.float32, copy=False)

        if subject_trials.shape[-1] != int(math.floor(7500 * args.target_sfreq / args.source_sfreq)):
            raise ValueError(
                f"Unexpected resampled length for {subject_path.name}: {subject_trials.shape[-1]}"
            )

        subject_output_dir = windows_dir / subject_id
        subject_output_dir.mkdir(parents=True, exist_ok=True)

        for video_index in range(1, 29):
            emotion = FACED_LABELS[video_index]
            label = EMOTION_TO_INDEX[emotion]
            trial = subject_trials[video_index - 1]
            trial_id = f"{subject_id}_vid{video_index:02d}"
            max_start = trial.shape[-1] - window_size
            if max_start < 0:
                raise ValueError(
                    f"Window size {window_size} is longer than trial length {trial.shape[-1]}"
                )

            for window_index, start in enumerate(range(0, max_start + 1, stride_size)):
                stop = start + window_size
                signal = trial[:, start:stop].astype(np.float32, copy=False)
                sample = {
                    "signal": signal,
                    "label": label,
                    "emotion": emotion,
                    "subject": subject_id,
                    "video_index": video_index,
                    "trial_id": trial_id,
                    "window_index": window_index,
                    "start_sample": start,
                    "target_sfreq": args.target_sfreq,
                    "ch_names": LABRAM_FACED_CH_NAMES,
                }
                sample_name = f"{trial_id}_win{window_index:03d}.pkl"
                sample_path = subject_output_dir / sample_name
                with sample_path.open("wb") as handle:
                    pickle.dump(sample, handle, protocol=pickle.HIGHEST_PROTOCOL)

                metadata_rows.append(
                    {
                        "subject": subject_id,
                        "video_index": video_index,
                        "emotion": emotion,
                        "label": label,
                        "trial_id": trial_id,
                        "window_index": window_index,
                        "start_sample": start,
                        "file_path": str(sample_path.resolve()),
                    }
                )

    metadata = pd.DataFrame(metadata_rows).sort_values(
        ["subject", "video_index", "window_index"]
    )
    metadata.to_csv(output_dir / "metadata.csv", index=False)

    folds = split_subjects(subject_ids, args.n_folds, args.split_seed)
    with (output_dir / "folds.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "n_folds": args.n_folds,
                "split_seed": args.split_seed,
                "subjects": subject_ids,
                "folds": folds,
            },
            handle,
            indent=2,
        )

    with (output_dir / "dataset_info.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "source_sfreq": args.source_sfreq,
                "target_sfreq": args.target_sfreq,
                "window_seconds": args.window_seconds,
                "stride_seconds": args.stride_seconds,
                "window_size_samples": window_size,
                "stride_size_samples": stride_size,
                "label_to_index": EMOTION_TO_INDEX,
                "channel_names": LABRAM_FACED_CH_NAMES,
            },
            handle,
            indent=2,
        )

    print(f"wrote {len(metadata_rows)} windows to {windows_dir}")
    print(f"wrote metadata to {output_dir / 'metadata.csv'}")
    print(f"wrote subject folds to {output_dir / 'folds.json'}")


if __name__ == "__main__":
    main()
