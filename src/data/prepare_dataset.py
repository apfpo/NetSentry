from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "sample_dataset.csv"

RANDOM_SEED = 42
SAMPLES_PER_CLASS = 5_000
CHUNK_SIZE = 10_000

CLASS_MAPPING = {
    "benign": ("BenignTraffic", 0),
    "ddos": ("DDoS-SYN_Flood", 1),
    "dos": ("DoS-TCP_Flood", 1),
    "mirai": ("Mirai-greeth_flood", 1),
    "recon": ("Recon-PortScan", 1),
}


def sample_file(
    file_path: Path,
    limit: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sampled = pd.DataFrame()
    expected_columns = None

    for chunk in pd.read_csv(file_path, chunksize=CHUNK_SIZE):
        if expected_columns is None:
            expected_columns = list(chunk.columns)

        if list(chunk.columns) != expected_columns:
            raise ValueError(f"Inconsistent columns: {file_path}")

        chunk = chunk.apply(pd.to_numeric, errors="coerce")
        chunk = chunk.replace([np.inf, -np.inf], np.nan)
        chunk = chunk.dropna()

        if chunk.empty:
            continue

        chunk["_sample_priority"] = rng.random(len(chunk))

        sampled = pd.concat(
            [sampled, chunk],
            ignore_index=True,
        ).nsmallest(limit, "_sample_priority")

    if sampled.empty:
        raise ValueError(f"No valid rows found: {file_path}")

    return sampled.drop(columns="_sample_priority").reset_index(drop=True)


def prepare_dataset() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = []
    reference_columns = None

    for index, (folder, (attack_type, binary_label)) in enumerate(
        CLASS_MAPPING.items()
    ):
        files = sorted((RAW_DIR / folder).glob("*.csv"))

        if len(files) != 1:
            raise ValueError(
                f"Expected exactly one CSV in {folder}, found {len(files)}."
            )

        file_path = files[0]
        print(f"Processing {attack_type}...")

        dataframe = sample_file(
            file_path=file_path,
            limit=SAMPLES_PER_CLASS,
            seed=RANDOM_SEED + index,
        )

        if reference_columns is None:
            reference_columns = list(dataframe.columns)
        elif list(dataframe.columns) != reference_columns:
            raise ValueError(f"Feature schema mismatch in {file_path}")

        dataframe["attack_type"] = attack_type
        dataframe["binary_label"] = binary_label

        datasets.append(dataframe)

        print(f"  Selected rows: {len(dataframe)}")

    combined = pd.concat(datasets, ignore_index=True)

    combined = combined.sample(
        frac=1,
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)

    combined.to_csv(OUTPUT_FILE, index=False)

    print("\nDataset preparation completed.")
    print(f"Total rows: {len(combined):,}")
    print(f"Feature count: {len(reference_columns)}")

    print("\nClass distribution:")
    print(combined["attack_type"].value_counts().to_string())

    duplicated = combined.duplicated(subset=reference_columns).sum()
    print(f"\nDuplicate feature rows: {duplicated:,}")

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    prepare_dataset()
