"""Clean and summarize METR-LA and PEMS-BAY sensor matrices."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import PROJECT_ROOT, TRAFFIC_DATA_DIR


RAW_DIR = TRAFFIC_DATA_DIR / "raw"
OUTPUT_DIR = TRAFFIC_DATA_DIR / "processed" / "sensor_datasets"
DATASETS = {
    "METR-LA": ("vel_metr_la.csv", "wam_metr_la.csv"),
    "PEMS-BAY": ("vel_pems_bay.csv", "wam_pems_bay.csv"),
}
SAMPLE_FREQUENCY = "5min"


def process_files(dataset_name, speed_path, adjacency_path, output_dir):
    """Validate, regularize and save one speed/adjacency dataset."""
    speed_path = Path(speed_path)
    adjacency_path = Path(adjacency_path)
    output_dir = Path(output_dir)
    if not speed_path.is_file():
        raise FileNotFoundError(f"Speed matrix not found: {speed_path}")
    if not adjacency_path.is_file():
        raise FileNotFoundError(f"Adjacency matrix not found: {adjacency_path}")

    raw_speed = pd.read_csv(speed_path, index_col=0)
    timestamps = pd.to_datetime(raw_speed.index, errors="coerce")
    if timestamps.isna().any():
        raise ValueError(f"{dataset_name}: invalid timestamp in speed matrix.")
    if timestamps.has_duplicates:
        raise ValueError(f"{dataset_name}: duplicate timestamps in speed matrix.")
    if len(timestamps) < 2 or not timestamps.is_monotonic_increasing:
        raise ValueError(f"{dataset_name}: timestamps must be chronological.")
    if any(
        timestamp.second != 0
        or timestamp.microsecond != 0
        or timestamp.minute % 5 != 0
        for timestamp in timestamps
    ):
        raise ValueError(f"{dataset_name}: timestamps must align to 5-minute intervals.")

    raw_speed.index = pd.DatetimeIndex(timestamps, name="timestamp")
    sensor_ids = [str(column) for column in raw_speed.columns]
    if len(sensor_ids) != len(set(sensor_ids)):
        raise ValueError(f"{dataset_name}: duplicate sensor IDs.")
    raw_speed.columns = sensor_ids
    speed = raw_speed.apply(pd.to_numeric, errors="coerce")
    values = speed.to_numpy(dtype=float)
    invalid_value_count = int((~np.isfinite(values) | (values < 0)).sum())
    speed = speed.mask(~np.isfinite(speed) | (speed < 0))

    full_index = pd.date_range(
        start=speed.index[0],
        end=speed.index[-1],
        freq=SAMPLE_FREQUENCY,
        name="timestamp",
    )
    expected_rows = len(full_index)
    missing_timestamps = expected_rows - len(speed)
    speed = speed.reindex(full_index)
    missing_cells_before_fill = int(speed.isna().sum().sum())
    if speed.isna().all(axis=0).any():
        empty_sensors = speed.columns[speed.isna().all(axis=0)].tolist()
        raise ValueError(
            f"{dataset_name}: sensor columns contain no valid speeds: {empty_sensors}"
        )

    speed = speed.interpolate(method="time", limit_direction="both")
    speed = speed.fillna(speed.median())
    if speed.isna().any().any():
        raise ValueError(f"{dataset_name}: missing speed values remain after cleaning.")
    if not np.isfinite(speed.to_numpy(dtype=float)).all():
        raise ValueError(f"{dataset_name}: non-finite speed values remain after cleaning.")

    adjacency = pd.read_csv(adjacency_path, header=None)
    adjacency = adjacency.apply(pd.to_numeric, errors="coerce")
    adjacency_values = adjacency.to_numpy(dtype=float)
    sensor_count = len(sensor_ids)
    if adjacency_values.shape != (sensor_count, sensor_count):
        raise ValueError(
            f"{dataset_name}: adjacency shape {adjacency_values.shape} does not match "
            f"{sensor_count} sensors."
        )
    if not np.isfinite(adjacency_values).all() or (adjacency_values < 0).any():
        raise ValueError(f"{dataset_name}: adjacency matrix has invalid values.")
    if not np.allclose(adjacency_values, adjacency_values.T, atol=1e-8):
        raise ValueError(f"{dataset_name}: adjacency matrix is not symmetric.")

    output_dir.mkdir(parents=True, exist_ok=True)
    speed_output = output_dir / "speed_clean.csv"
    adjacency_output = output_dir / "adjacency_clean.csv"
    sensor_summary_output = output_dir / "sensor_summary.csv"
    metadata_output = output_dir / "preprocessing_metadata.json"

    speed.rename_axis("timestamp").to_csv(speed_output, index=True)
    pd.DataFrame(adjacency_values, index=sensor_ids, columns=sensor_ids).to_csv(
        adjacency_output,
        index_label="sensor_id",
    )
    sensor_summary = speed.agg(["count", "mean", "std", "min", "median", "max"]).T
    sensor_summary.index.name = "sensor_id"
    sensor_summary.to_csv(sensor_summary_output)

    off_diagonal_count = sensor_count * (sensor_count - 1)
    off_diagonal = adjacency_values.copy()
    np.fill_diagonal(off_diagonal, 0)
    metadata = {
        "dataset": dataset_name,
        "source_speed_file": speed_path.name,
        "source_adjacency_file": adjacency_path.name,
        "rows_before": int(len(raw_speed)),
        "rows_after": int(len(speed)),
        "sensor_count": int(sensor_count),
        "start_time": speed.index.min().isoformat(),
        "end_time": speed.index.max().isoformat(),
        "sampling_interval": SAMPLE_FREQUENCY,
        "missing_timestamps_inserted": int(missing_timestamps),
        "missing_speed_cells_filled": int(missing_cells_before_fill),
        "invalid_speed_cells_replaced": int(invalid_value_count),
        "adjacency_nonzero_density": (
            float(np.count_nonzero(off_diagonal) / off_diagonal_count)
            if off_diagonal_count
            else 0.0
        ),
    }
    metadata_output.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


def preprocess_datasets(dataset_names=None):
    selected = dataset_names or list(DATASETS)
    summaries = []
    for dataset_name in selected:
        if dataset_name not in DATASETS:
            raise ValueError(
                f"Unknown dataset {dataset_name!r}; choose from {', '.join(DATASETS)}."
            )
        speed_file, adjacency_file = DATASETS[dataset_name]
        summary = process_files(
            dataset_name,
            RAW_DIR / speed_file,
            RAW_DIR / adjacency_file,
            OUTPUT_DIR / dataset_name,
        )
        summaries.append(summary)
        print(
            f"{dataset_name}: {summary['rows_before']} -> "
            f"{summary['rows_after']} rows, {summary['sensor_count']} sensors, "
            f"{summary['missing_timestamps_inserted']} timestamp gaps filled."
        )

    PROJECT_ROOT.joinpath("evaluation").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(
        PROJECT_ROOT / "evaluation" / "traffic_sensor_dataset_summary.csv",
        index=False,
    )
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS),
        help="Process only METR-LA or PEMS-BAY; default processes both.",
    )
    args = parser.parse_args()
    preprocess_datasets([args.dataset] if args.dataset else None)


if __name__ == "__main__":
    main()
