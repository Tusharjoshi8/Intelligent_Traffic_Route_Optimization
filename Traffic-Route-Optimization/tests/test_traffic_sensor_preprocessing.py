import pandas as pd

from preprocessing.traffic_sensor_preprocessing import process_files


def test_sensor_preprocessing_fills_missing_five_minute_timestamp(tmp_path):
    speed_path = tmp_path / "speed.csv"
    adjacency_path = tmp_path / "adjacency.csv"
    output_dir = tmp_path / "processed"

    speed = pd.DataFrame(
        {"sensor_a": [10.0, 20.0], "sensor_b": [20.0, 40.0]},
        index=pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:10"]),
    )
    speed.to_csv(speed_path, index_label="timestamp")
    pd.DataFrame([[1.0, 0.5], [0.5, 1.0]]).to_csv(
        adjacency_path,
        header=False,
        index=False,
    )

    metadata = process_files(
        "TEST",
        speed_path,
        adjacency_path,
        output_dir,
    )
    cleaned = pd.read_csv(output_dir / "speed_clean.csv")

    assert metadata["rows_before"] == 2
    assert metadata["rows_after"] == 3
    assert metadata["missing_timestamps_inserted"] == 1
    assert metadata["sensor_count"] == 2
    assert cleaned.loc[1, "sensor_a"] == 15.0
    assert cleaned.loc[1, "sensor_b"] == 30.0
    assert cleaned.isna().sum().sum() == 0


def test_sensor_preprocessing_rejects_mismatched_adjacency_shape(tmp_path):
    speed_path = tmp_path / "speed.csv"
    adjacency_path = tmp_path / "adjacency.csv"
    speed = pd.DataFrame(
        {"sensor_a": [10.0, 20.0], "sensor_b": [20.0, 40.0]},
        index=pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:05"]),
    )
    speed.to_csv(speed_path, index_label="timestamp")
    pd.DataFrame([[1.0]]).to_csv(adjacency_path, header=False, index=False)

    try:
        process_files(
            "TEST",
            speed_path,
            adjacency_path,
            tmp_path / "processed",
        )
    except ValueError as error:
        assert "does not match" in str(error)
    else:
        raise AssertionError("Mismatched sensor adjacency shape was accepted.")
