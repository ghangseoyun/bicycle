import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from bike_sharing import (
    FEATURE_COLUMNS,
    _clean_chunk,
    congestion_level,
    _csv_specs,
    load_model,
    load_hourly_rentals,
    predict_rentals,
    required_bikes,
    train_and_save,
)


class FakeModel:
    def __init__(self, prediction):
        self.prediction = prediction
        self.input = None

    def predict(self, frame):
        self.input = frame
        return [self.prediction]


class BikeSharingTests(unittest.TestCase):
    def test_clean_chunk_parses_seoul_timestamp_and_filters_year(self):
        chunk = pd.DataFrame(
            {
                "RENT_DT": ["2023-01-02/07", "2022-12-31/23", "invalid"],
                "RENT_ID": ["00123", "00123", "00456"],
            }
        )
        spec = type(
            "Spec",
            (),
            {"time_column": "RENT_DT", "station_column": "RENT_ID"},
        )()

        result = _clean_chunk(chunk, spec, 2023)

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["station_id"], "00123")
        self.assertEqual(result.iloc[0]["datetime"], pd.Timestamp("2023-01-02 07:00"))

    def test_load_hourly_rentals_aggregates_csv_rows_by_station_and_hour(self):
        with TemporaryDirectory() as directory:
            raw_dir = Path(directory)
            csv_path = raw_dir / "rentals.csv"
            csv_path.write_text(
                "RENT_DT,RENT_ID\n"
                "2023-01-01/00,00123\n"
                "2023-01-01/00,00123\n"
                "2023-01-01/01,00456\n"
                "2022-12-31/23,00123\n",
                encoding="utf-8",
            )

            counts, station_ids = load_hourly_rentals(
                raw_dir, year=2023, top_n_stations=1, chunksize=2
            )

        self.assertEqual(station_ids, ["00123"])
        self.assertEqual(len(counts), 1)
        self.assertEqual(counts.iloc[0]["rentals"], 2)
        self.assertEqual(counts.iloc[0]["datetime"], pd.Timestamp("2023-01-01 00:00"))

    def test_csv_specs_recognizes_official_seoul_rental_headers(self):
        with TemporaryDirectory() as directory:
            raw_dir = Path(directory)
            csv_path = raw_dir / "official.csv"
            csv_path.write_text(
                "자전거번호,대여일시,대여 대여소번호,대여대여소ID,반납일시\n"
                "bike-1,2025-01-01/00,00123,station-123,2025-01-01/01\n",
                encoding="cp949",
            )

            spec = _csv_specs(raw_dir)[0]

        self.assertEqual(spec.time_column, "대여일시")
        self.assertEqual(spec.station_column, "대여 대여소번호")

    def test_required_bikes_accounts_for_reserve_and_current_stock(self):
        self.assertEqual(required_bikes(10.1, 7, 0.2), 6)
        self.assertEqual(required_bikes(10, 20, 0.2), 0)

    def test_required_bikes_rejects_negative_or_non_finite_inputs(self):
        for values in [(-1, 0, 0.2), (1, -1, 0.2), (1, 0, -0.1), (float("inf"), 0, 0)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                required_bikes(*values)

    def test_congestion_uses_station_thresholds(self):
        self.assertEqual(congestion_level(5, 5, 10), "여유")
        self.assertEqual(congestion_level(7, 5, 10), "보통")
        self.assertEqual(congestion_level(11, 5, 10), "혼잡")

    def test_predict_rentals_builds_expected_model_input(self):
        model = FakeModel(3.7)
        artifact = {"model": model, "station_ids": ["00123"]}

        result = predict_rentals(
            artifact,
            "00123",
            "2023-01-02",
            7,
            -2.0,
            1.5,
            3.0,
        )

        self.assertEqual(result, 3.7)
        self.assertEqual(list(model.input.columns), FEATURE_COLUMNS)
        self.assertEqual(model.input.iloc[0]["month"], "1")
        self.assertEqual(model.input.iloc[0]["day_of_week"], str(date(2023, 1, 2).weekday()))
        self.assertEqual(model.input.iloc[0]["hour"], "7")

    def test_training_saves_a_loadable_model_and_metrics(self):
        hours = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
        weather = pd.DataFrame(
            {
                "datetime": hours,
                "temperature_c": [(index % 24 - 12) / 2 for index in range(len(hours))],
                "precipitation_mm": [float(index % 5 == 0) for index in range(len(hours))],
                "wind_speed_ms": [2.0 + index % 3 for index in range(len(hours))],
            }
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            rows = []
            for index, timestamp in enumerate(hours):
                row = {
                    "RENT_DT": timestamp.strftime("%Y-%m-%d/%H"),
                    "RENT_ID": "00123",
                }
                rows.append(row)
                if index % 4 == 0:
                    rows.append(row)
            pd.DataFrame(rows).to_csv(raw_dir / "rentals.csv", index=False)
            model_path = root / "models" / "bike_demand.joblib"

            with patch("bike_sharing.fetch_weather", return_value=weather):
                trained = train_and_save(
                    raw_dir, model_path=model_path, year=2023, top_n_stations=1
                )
            loaded = load_model(model_path)

        self.assertEqual(trained["station_ids"], ["00123"])
        self.assertEqual(set(loaded["metrics"]), {"r2", "mae", "rmse"})
        self.assertEqual(set(loaded["congestion_thresholds"]["00123"]), {"p50", "p85"})
        self.assertTrue(all(pd.notna(value) for value in loaded["metrics"].values()))


if __name__ == "__main__":
    unittest.main()
