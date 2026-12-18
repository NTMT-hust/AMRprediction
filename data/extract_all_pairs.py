"""Extract binary isolate-drug susceptibility pairs from all DRIAMS clean CSVs."""

import os
import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRIAMS_ROOT = PROJECT_ROOT.parent.parent / "DRIAMS"
OUTPUT_PATH = Path(__file__).with_name("all_pairs.csv")


def extract_pairs(root: Path) -> pd.DataFrame:
    pair_frames = []

    for folder, _, filenames in os.walk(root):
        for filename in filenames:
            if not filename.lower().endswith("clean.csv"):
                continue

            csv_path = Path(folder) / filename
            metadata = pd.read_csv(csv_path, dtype={"code": "string"}, low_memory=False)
            if "code" not in metadata.columns:
                print(f"Skipping {csv_path}: missing 'code' column")
                continue

            # Expected path structure: DRIAMS-A/id/2016/2016_clean.csv
            site = next(
                (part for part in csv_path.parts if part.upper() in {
                    "DRIAMS-A", "DRIAMS-B", "DRIAMS-C", "DRIAMS-D"
                }),
                None,
            )
            year = csv_path.parent.name

            # DRIAMS clean files store isolate metadata in the first three columns;
            # antimicrobial susceptibility results follow those columns.
            drug_columns = list(metadata.columns[3:])
            if not drug_columns:
                continue

            long = metadata.melt(
                id_vars=["code"],
                value_vars=drug_columns,
                var_name="drugname",
                value_name="result",
            )
            long["result"] = long["result"].astype("string").str.strip().str.upper()
            long = long[long["result"].isin(["S", "R"])].copy()
            if long.empty:
                continue

            # Include site and year because codes may repeat between datasets.
            if site is None:
                long["isolate_id"] =long["code"].astype(str)
            else:
                long["isolate_id"] =long["code"].astype(str)
            # Resistance is the positive class: R=1, S=0.
            long["label"] = long["result"].map({"R": 1, "S": 0}).astype("int64")
            pair_frames.append(long[["isolate_id", "drugname", "label"]])

    if not pair_frames:
        raise ValueError(f"No S/R susceptibility pairs found under {root}")

    return pd.concat(pair_frames, ignore_index=True).drop_duplicates(
        subset=["isolate_id", "drugname", "label"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "driams_root",
        nargs="?",
        type=Path,
        default=DEFAULT_DRIAMS_ROOT,
        help=f"DRIAMS directory (default: {DEFAULT_DRIAMS_ROOT})",
    )
    args = parser.parse_args()
    pairs = extract_pairs(args.driams_root)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(pairs):,} pairs to {OUTPUT_PATH}")
    print(f"Unique isolates: {pairs['isolate_id'].nunique():,}")
    print(f"Unique drugs: {pairs['drugname'].nunique():,}")
    print("Labels (1=R positive, 0=S):")
    print(pairs["label"].value_counts().sort_index().rename(index={0: "S", 1: "R"}))
