"""Build fixed manifests from the official PraNet train/test folders.

The script never copies images. It creates:

* train_dev.csv / val_dev.csv: model-development split from official training data;
* train_full.csv: all 900 Kvasir + 550 ClinicDB images for final retraining;
* test_official.csv: the five official PraNet test datasets;
* test_extended.csv: optional PolypGen and PolypDB rows from an existing manifest;
* test_all.csv: official plus extended tests.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
OFFICIAL_TEST_NAMES = {
    "Kvasir": "Kvasir-SEG",
    "CVC-ClinicDB": "CVC-ClinicDB",
    "CVC-ColonDB": "CVC-ColonDB",
    "ETIS-LaribPolypDB": "ETIS-LaribPolypDB",
    "CVC-300": "CVC-300",
}
EXPECTED_COUNTS = {
    "train": {"Kvasir-SEG": 900, "CVC-ClinicDB": 550},
    "test": {
        "Kvasir-SEG": 100,
        "CVC-ClinicDB": 62,
        "CVC-ColonDB": 380,
        "ETIS-LaribPolypDB": 196,
        "CVC-300": 60,
    },
}


def image_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        [path for path in folder.iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda path: path.name.lower(),
    )


def find_child(root: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        candidate = root / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"None of {names} exists under {root}")


def pairing_key(path: Path) -> str:
    stem = path.stem.lower().removesuffix("_mask")
    return stem.rstrip("]")


def pair_folder(root: Path) -> list[tuple[Path, Path]]:
    image_dir = find_child(root, ("images", "image", "Original"))
    mask_dir = find_child(root, ("masks", "mask", "Ground Truth"))
    masks = {pairing_key(path): path for path in image_files(mask_dir)}
    pairs = []
    for image_path in image_files(image_dir):
        mask_path = masks.get(pairing_key(image_path))
        if mask_path is None:
            raise RuntimeError(f"No mask for {image_path}")
        pairs.append((image_path, mask_path))
    if not pairs:
        raise RuntimeError(f"No image/mask pairs under {root}")
    return pairs


def full_dataset_stems(root: Path) -> set[str]:
    image_dir = find_child(root, ("images", "image", "PNG/Original"))
    return {pairing_key(path) for path in image_files(image_dir)}


def clinic_sequences(clinic_root: Path) -> dict[str, str]:
    metadata_path = clinic_root / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            "ClinicDB metadata.csv is required for sequence-level validation splitting"
        )
    with metadata_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return {
        Path(row["png_image_path"]).stem.lower(): str(row["sequence_id"])
        for row in rows
    }


def make_row(
    image_path: Path,
    mask_path: Path,
    dataset: str,
    group: str,
    sequence_id: str,
    split: str,
    role: str,
) -> dict[str, str]:
    return {
        "dataset": dataset,
        "group": group,
        "sequence_id": sequence_id,
        "image_path": str(image_path.resolve()),
        "mask_path": str(mask_path.resolve()),
        "sample_id": f"{dataset}/{group}/{image_path.stem}",
        "split": split,
        "role": role,
        "label_available": "1",
        "protocol": "pranet_style_v1",
    }


def official_train_rows(args) -> list[dict[str, str]]:
    train_root = args.pranet_train_root
    # Accept either .../TrainDataset or its parent.
    if (train_root / "TrainDataset").is_dir():
        train_root = train_root / "TrainDataset"
    kvasir_stems = full_dataset_stems(args.kvasir_full_root)
    clinic_stems = full_dataset_stems(args.clinic_full_root)
    sequence_by_stem = clinic_sequences(args.clinic_full_root)
    rows = []
    for image_path, mask_path in pair_folder(train_root):
        key = pairing_key(image_path)
        in_kvasir = key in kvasir_stems
        in_clinic = key in clinic_stems
        if in_kvasir == in_clinic:
            raise RuntimeError(
                f"Cannot uniquely identify official training sample source: {image_path.name}"
            )
        if in_kvasir:
            dataset, group, sequence_id = "Kvasir-SEG", "all", ""
        else:
            sequence_id = sequence_by_stem.get(key, "")
            if not sequence_id:
                raise RuntimeError(f"No ClinicDB sequence metadata for {image_path.name}")
            dataset = "CVC-ClinicDB"
            group = f"sequence_{sequence_id}"
        rows.append(make_row(
            image_path, mask_path, dataset, group, sequence_id,
            "train_full", "final_training",
        ))
    return rows


def official_test_rows(args) -> list[dict[str, str]]:
    test_root = args.pranet_test_root
    if (test_root / "TestDataset").is_dir():
        test_root = test_root / "TestDataset"
    rows = []
    for folder_name, dataset in OFFICIAL_TEST_NAMES.items():
        dataset_root = test_root / folder_name
        for image_path, mask_path in pair_folder(dataset_root):
            rows.append(make_row(
                image_path, mask_path, dataset, "official_test", "",
                "test_official", "official_test",
            ))
    return rows


def split_individual(rows: list[dict[str, str]], val_fraction: float, seed: int):
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    val_count = round(len(shuffled) * val_fraction)
    return shuffled[val_count:], shuffled[:val_count]


def split_groups(rows: list[dict[str, str]], val_fraction: float, seed: int):
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["sequence_id"]].append(row)
    if "" in groups:
        raise RuntimeError("ClinicDB rows require non-empty sequence_id")
    target = len(rows) * val_fraction
    best = None
    items = list(groups.items())
    for trial in range(3000):
        shuffled = items[:]
        random.Random(seed + trial).shuffle(shuffled)
        val_groups = []
        count = 0
        for _, group_rows in shuffled:
            if abs((count + len(group_rows)) - target) <= abs(count - target):
                val_groups.append(group_rows)
                count += len(group_rows)
        score = abs(count - target)
        if best is None or score < best[0]:
            best = (score, val_groups)
    val_ids = {id(row) for group in best[1] for row in group}
    train = [row for row in rows if id(row) not in val_ids]
    val = [row for row in rows if id(row) in val_ids]
    return train, val


def development_split(rows, val_fraction: float, seed: int):
    kvasir = [row for row in rows if row["dataset"] == "Kvasir-SEG"]
    clinic = [row for row in rows if row["dataset"] == "CVC-ClinicDB"]
    k_train, k_val = split_individual(kvasir, val_fraction, seed)
    c_train, c_val = split_groups(clinic, val_fraction, seed)
    train, val = k_train + c_train, k_val + c_val
    for row in train:
        row["split"], row["role"] = "train_dev", "development"
    for row in val:
        row["split"], row["role"] = "val_dev", "model_selection"
    return train, val


def read_extended_manifest(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    if not path.is_file():
        raise FileNotFoundError(f"External manifest not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        source = list(csv.DictReader(handle))
    rows = []
    for original in source:
        if original.get("dataset") not in {"PolypGen", "PolypDB"}:
            continue
        row = dict(original)
        row.update({
            "split": "test_extended",
            "role": "extended_test",
            "label_available": "1",
            "protocol": "pranet_style_v1",
        })
        rows.append(row)
    return rows


def validate_counts(train_rows, test_rows, allow_nonstandard_counts: bool):
    actual_train = Counter(row["dataset"] for row in train_rows)
    actual_test = Counter(row["dataset"] for row in test_rows)
    errors = []
    for dataset, expected in EXPECTED_COUNTS["train"].items():
        if actual_train[dataset] != expected:
            errors.append(f"train {dataset}: expected {expected}, got {actual_train[dataset]}")
    for dataset, expected in EXPECTED_COUNTS["test"].items():
        if actual_test[dataset] != expected:
            errors.append(f"test {dataset}: expected {expected}, got {actual_test[dataset]}")
    if errors and not allow_nonstandard_counts:
        raise RuntimeError(
            "Official PraNet counts do not match:\n- " + "\n- ".join(errors) +
            "\nUse --allow-nonstandard-counts only for debugging."
        )
    return errors


def validate_disjoint(manifests: dict[str, list[dict[str, str]]], verify_paths: bool):
    seen = {}
    for manifest_name, rows in manifests.items():
        for row in rows:
            sample_id = row["sample_id"]
            duplicate_pair = {seen.get(sample_id), manifest_name}
            allowed_training_duplicate = (
                "train_full.csv" in duplicate_pair
                and bool(duplicate_pair & {"train_dev.csv", "val_dev.csv"})
            )
            if sample_id in seen and not allowed_training_duplicate:
                raise RuntimeError(
                    f"Unexpected duplicate {sample_id}: {seen[sample_id]}, {manifest_name}"
                )
            seen[sample_id] = manifest_name
            if verify_paths:
                for field in ("image_path", "mask_path"):
                    if not Path(row[field]).is_file():
                        raise FileNotFoundError(row[field])


def write_csv(path: Path, rows: list[dict[str, str]]):
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    train_full = official_train_rows(args)
    test_official = official_test_rows(args)
    count_warnings = validate_counts(
        train_full, test_official, args.allow_nonstandard_counts
    )
    train_dev, val_dev = development_split(
        train_full, args.val_fraction, args.seed
    )
    test_extended = read_extended_manifest(args.external_manifest)
    manifests = {
        "train_dev.csv": train_dev,
        "val_dev.csv": val_dev,
        "train_full.csv": train_full,
        "test_official.csv": test_official,
        "test_extended.csv": test_extended,
        "test_all.csv": test_official + test_extended,
    }
    validate_disjoint(
        {name: rows for name, rows in manifests.items() if name != "test_all.csv"},
        args.verify_paths,
    )
    for name, rows in manifests.items():
        write_csv(args.output_dir / name, rows)
    summary = {
        "protocol": "pranet_style_v1",
        "seed": args.seed,
        "val_fraction_within_official_training": args.val_fraction,
        "size_protocol": {
            "primary": "Small <5% versus Non-small >=5%",
            "descriptive": "Small <5%, Medium 5%-15%, Large >=15%",
            "hard_subset": "Tiny <=1%",
        },
        "counts": {name: len(rows) for name, rows in manifests.items()},
        "by_manifest_dataset": {
            name: dict(sorted(Counter(row["dataset"] for row in rows).items()))
            for name, rows in manifests.items()
        },
        "count_warnings": count_warnings,
    }
    with (args.output_dir / "protocol_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pranet-train-root", type=Path, required=True)
    parser.add_argument("--pranet-test-root", type=Path, required=True)
    parser.add_argument("--kvasir-full-root", type=Path,
                        default=Path(r"D:\download\kvasir-seg"))
    parser.add_argument("--clinic-full-root", type=Path,
                        default=Path(r"D:\download\CVC-ClinicDB"))
    parser.add_argument("--external-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--verify-paths", action="store_true")
    parser.add_argument("--allow-nonstandard-counts", action="store_true")
    args = parser.parse_args()
    if not 0.0 < args.val_fraction < 0.5:
        parser.error("--val-fraction must be between 0 and 0.5")
    return args


if __name__ == "__main__":
    main(build_parser())
