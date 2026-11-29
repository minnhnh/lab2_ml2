"""Loading and structural validation for the original UCI HAR archive."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def find_har_dataset_root(search_path: str | Path) -> Path:
    """Find the extracted ``UCI HAR Dataset`` directory below ``search_path``."""

    search_path = Path(search_path).expanduser().resolve()
    if not search_path.exists():
        raise FileNotFoundError(f"HAR data path does not exist: {search_path}")

    candidates = [search_path] if (search_path / "features.txt").is_file() else []
    candidates.extend(
        path.parent
        for path in search_path.rglob("features.txt")
        if path.parent not in candidates
    )

    valid_candidates = [
        root
        for root in candidates
        if all(
            (root / relative_path).is_file()
            for relative_path in (
                "activity_labels.txt",
                "train/X_train.txt",
                "train/y_train.txt",
                "train/subject_train.txt",
                "test/X_test.txt",
                "test/y_test.txt",
                "test/subject_test.txt",
            )
        )
    ]

    if len(valid_candidates) != 1:
        raise FileNotFoundError(
            "Expected exactly one extracted UCI HAR Dataset directory containing "
            "features.txt, train/X_train.txt, and test/X_test.txt; found "
            f"{len(valid_candidates)} under {search_path}."
        )
    return valid_candidates[0]


def load_har_dataset(search_path: str | Path) -> dict[str, object]:
    """Load both prescribed splits, preserving labels and subjects separately.

    Feature names are prefixed by their one-based UCI feature index. This keeps
    column names unique while preserving the published feature order and names.
    """

    root = find_har_dataset_root(search_path)
    feature_metadata = pd.read_csv(
        root / "features.txt",
        sep=r"\s+",
        header=None,
        names=["feature_id", "feature_name"],
    )
    if len(feature_metadata) != 561:
        raise ValueError(
            f"Expected 561 feature definitions, found {len(feature_metadata)}."
        )
    feature_columns = [
        f"{int(feature_id):03d}_{feature_name}"
        for feature_id, feature_name in feature_metadata.itertuples(
            index=False, name=None
        )
    ]

    activity_labels = pd.read_csv(
        root / "activity_labels.txt",
        sep=r"\s+",
        header=None,
        names=["activity_id", "activity_name"],
    )

    feature_parts: list[pd.DataFrame] = []
    label_parts: list[pd.Series] = []
    subject_parts: list[pd.Series] = []
    split_parts: list[pd.Series] = []
    for split in ("train", "test"):
        split_suffix = "train" if split == "train" else "test"
        features = pd.read_csv(
            root / split / f"X_{split_suffix}.txt",
            sep=r"\s+",
            header=None,
            names=feature_columns,
        )
        labels = pd.read_csv(
            root / split / f"y_{split_suffix}.txt",
            sep=r"\s+",
            header=None,
            names=["activity_id"],
        )["activity_id"]
        subjects = pd.read_csv(
            root / split / f"subject_{split_suffix}.txt",
            sep=r"\s+",
            header=None,
            names=["subject_id"],
        )["subject_id"]

        if not (len(features) == len(labels) == len(subjects)):
            raise ValueError(f"Mismatched row counts in the {split} split.")
        feature_parts.append(features)
        label_parts.append(labels)
        subject_parts.append(subjects)
        split_parts.append(pd.Series(split, index=features.index, name="source_split"))

    X = pd.concat(feature_parts, ignore_index=True)
    y = pd.concat(label_parts, ignore_index=True).rename("activity_id")
    subjects = pd.concat(subject_parts, ignore_index=True).rename("subject_id")
    source_split = pd.concat(split_parts, ignore_index=True).rename("source_split")

    return {
        "root": root,
        "X": X,
        "y": y,
        "subjects": subjects,
        "source_split": source_split,
        "activity_labels": activity_labels,
        "feature_metadata": feature_metadata,
    }
