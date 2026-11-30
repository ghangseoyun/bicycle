from __future__ import annotations

import json
import math
import re
import ssl
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import certifi
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


MODEL_PATH = Path(__file__).parent / "models" / "bike_demand.joblib"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
SEOUL_LATITUDE = 37.5665
SEOUL_LONGITUDE = 126.9780
FEATURE_COLUMNS = [
    "station_id",
    "month",
    "day_of_week",
    "hour",
    "temperature_c",
    "precipitation_mm",
    "wind_speed_ms",
]
CATEGORICAL_COLUMNS = ["station_id", "month", "day_of_week", "hour"]
WEATHER_COLUMNS = ["temperature_c", "precipitation_mm", "wind_speed_ms"]

TIME_ALIASES = (
    "rentdt",
    "rentaldatetime",
    "rentaldate",
    "starttime",
    "startedat",
    "대여일시",
)
STATION_ALIASES = (
    "rentid",
    "rentalstationid",
    "startstationid",
    "대여대여소번호",
    "대여소번호",
    "대여소id",
    "대여대여소id",
)


@dataclass(frozen=True)
class CsvSpec:
    path: Path
    encoding: str
    time_column: str
    station_column: str


def _normalized_column(name: str) -> str:
    return re.sub(r"[\s_-]+", "", str(name)).lower()


def _detect_encoding(path: Path) -> str:
    with path.open("rb") as source:
        sample = source.read(128_000)
    try:
        sample.decode("utf-8-sig")
        return "utf-8-sig"
    except UnicodeDecodeError:
        return "cp949"


def _resolve_column(columns: list[str], aliases: tuple[str, ...], label: str) -> str:
    normalized = {_normalized_column(column): column for column in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    raise ValueError(
        f"대여 이력에서 {label} 열을 찾지 못했습니다. "
        f"확인한 열: {', '.join(columns)}"
    )


def _csv_specs(raw_dir: Path) -> list[CsvSpec]:
    paths = sorted(raw_dir.rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(
            f"CSV 파일이 없습니다: {raw_dir}. "
            "서울 따릉이 2025 대여이력 파일을 압축 해제해 넣어 주세요."
        )

    specs = []
    for path in paths:
        encoding = _detect_encoding(path)
        columns = list(pd.read_csv(path, nrows=0, encoding=encoding).columns)
        specs.append(
            CsvSpec(
                path=path,
                encoding=encoding,
                time_column=_resolve_column(columns, TIME_ALIASES, "대여일시"),
                station_column=_resolve_column(
                    columns, STATION_ALIASES, "대여소 번호"
                ),
            )
        )
    return specs


def _read_rental_chunks(spec: CsvSpec, chunksize: int):
    return pd.read_csv(
        spec.path,
        usecols=[spec.time_column, spec.station_column],
        dtype={spec.station_column: "string"},
        encoding=spec.encoding,
        chunksize=chunksize,
        low_memory=True,
    )


def _clean_chunk(chunk: pd.DataFrame, spec: CsvSpec, year: int) -> pd.DataFrame:
    station_ids = (
        chunk[spec.station_column]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    timestamps = pd.to_datetime(
        chunk[spec.time_column]
        .astype("string")
        .str.replace(
            r"^(\d{4}-\d{2}-\d{2})/(\d{2})$",
            r"\1 \2:00:00",
            regex=True,
        ),
        errors="coerce",
        format="mixed",
    )
    valid = (
        station_ids.notna()
        & station_ids.ne("")
        & timestamps.notna()
        & timestamps.dt.year.eq(year)
    )
    return pd.DataFrame(
        {
            "station_id": station_ids[valid].astype(str),
            "datetime": timestamps[valid].dt.floor("h"),
        }
    )


def load_hourly_rentals(
    raw_dir: Path,
    year: int = 2025,
    top_n_stations: int = 100,
    chunksize: int = 500_000,
) -> tuple[pd.DataFrame, list[str]]:
    """Read large trip CSVs in two passes and aggregate the busiest stations."""
    if top_n_stations < 1:
        raise ValueError("top_n_stations는 1 이상이어야 합니다.")
    specs = _csv_specs(raw_dir)
    station_totals: dict[str, int] = {}

    for spec in specs:
        for chunk in _read_rental_chunks(spec, chunksize):
            cleaned = _clean_chunk(chunk, spec, year)
            totals = cleaned["station_id"].value_counts()
            for station_id, count in totals.items():
                station_totals[station_id] = (
                    station_totals.get(station_id, 0) + int(count)
                )

    if not station_totals:
        raise ValueError(f"{year}년 대여 기록이 없습니다.")

    station_ids = [
        station_id
        for station_id, _ in sorted(
            station_totals.items(), key=lambda item: (-item[1], item[0])
        )[:top_n_stations]
    ]
    selected = set(station_ids)
    grouped_chunks = []

    for spec in specs:
        for chunk in _read_rental_chunks(spec, chunksize):
            cleaned = _clean_chunk(chunk, spec, year)
            cleaned = cleaned[cleaned["station_id"].isin(selected)]
            if not cleaned.empty:
                grouped_chunks.append(
                    cleaned.groupby(["station_id", "datetime"], as_index=False)
                    .size()
                    .rename(columns={"size": "rentals"})
                )

    if not grouped_chunks:
        raise ValueError(f"{year}년 선택한 대여소의 시간별 기록을 집계하지 못했습니다.")
    counts = pd.concat(grouped_chunks, ignore_index=True)
    counts = counts.groupby(
        ["station_id", "datetime"], as_index=False
    )["rentals"].sum()
    counts["rentals"] = counts["rentals"].astype("int32")
    return counts, station_ids


def fetch_weather(year: int) -> pd.DataFrame:
    params = urllib.parse.urlencode(
        {
            "latitude": SEOUL_LATITUDE,
            "longitude": SEOUL_LONGITUDE,
            "start_date": f"{year}-01-01",
            "end_date": f"{year}-12-31",
            "hourly": "temperature_2m,precipitation,wind_speed_10m",
            "wind_speed_unit": "ms",
            "timezone": "Asia/Seoul",
        }
    )
    request = urllib.request.Request(
        f"{WEATHER_URL}?{params}",
        headers={"User-Agent": "bike-sharing-demand-course-project/1.0"},
    )
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        payload = json.load(response)

    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError("Open-Meteo 응답에 시간별 날씨 데이터가 없습니다.")
    weather = pd.DataFrame(
        {
            "datetime": pd.to_datetime(hourly["time"]),
            "temperature_c": hourly["temperature_2m"],
            "precipitation_mm": hourly["precipitation"],
            "wind_speed_ms": hourly["wind_speed_10m"],
        }
    )
    if weather[WEATHER_COLUMNS].isna().any().any():
        raise ValueError("과거 날씨 응답에 비어 있는 값이 있습니다.")
    return weather


def build_training_frame(
    counts: pd.DataFrame,
    station_ids: list[str],
    weather: pd.DataFrame,
    year: int,
) -> pd.DataFrame:
    hours = pd.date_range(
        start=f"{year}-01-01 00:00:00",
        end=f"{year}-12-31 23:00:00",
        freq="h",
    )
    grid = pd.MultiIndex.from_product(
        [station_ids, hours], names=["station_id", "datetime"]
    ).to_frame(index=False)
    frame = grid.merge(counts, on=["station_id", "datetime"], how="left")
    frame["rentals"] = frame["rentals"].fillna(0).astype("int32")
    frame = frame.merge(weather, on="datetime", how="left", validate="many_to_one")
    if frame[WEATHER_COLUMNS].isna().any().any():
        raise ValueError(
            "날씨 데이터가 일부 시간대에 없습니다. "
            "대여 데이터와 날씨 데이터의 기간·시간대를 확인해 주세요."
        )
    frame["month"] = frame["datetime"].dt.month.astype(str)
    frame["day_of_week"] = frame["datetime"].dt.day_of_week.astype(str)
    frame["hour"] = frame["datetime"].dt.hour.astype(str)
    return frame


def train_and_save(
    raw_dir: Path,
    model_path: Path = MODEL_PATH,
    year: int = 2025,
    top_n_stations: int = 100,
) -> dict[str, Any]:
    counts, station_ids = load_hourly_rentals(
        raw_dir, year=year, top_n_stations=top_n_stations
    )
    weather = fetch_weather(year)
    frame = build_training_frame(counts, station_ids, weather, year)

    hours_in_year = len(
        pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    )
    cutoff = pd.Timestamp(f"{year}-01-01") + pd.Timedelta(
        hours=int(hours_in_year * 0.8)
    )
    train_mask = frame["datetime"] < cutoff
    train = frame.loc[train_mask]
    test = frame.loc[~train_mask]
    if train.empty or test.empty:
        raise ValueError("학습/평가 데이터가 비어 있습니다.")

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("weather", "passthrough", WEATHER_COLUMNS),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=20,
                    min_samples_leaf=2,
                    max_features=0.8,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(train[FEATURE_COLUMNS], train["rentals"])
    predictions = model.predict(test[FEATURE_COLUMNS]).clip(min=0)
    metrics = {
        "r2": float(r2_score(test["rentals"], predictions)),
        "mae": float(mean_absolute_error(test["rentals"], predictions)),
        "rmse": float(math.sqrt(mean_squared_error(test["rentals"], predictions))),
    }

    thresholds = {}
    for station_id, values in train.groupby("station_id")["rentals"]:
        thresholds[str(station_id)] = {
            "p50": float(values.quantile(0.50)),
            "p85": float(values.quantile(0.85)),
        }

    artifact = {
        "model": model,
        "station_ids": station_ids,
        "congestion_thresholds": thresholds,
        "metrics": metrics,
        "year": year,
        "cutoff": cutoff.isoformat(),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    return artifact


def load_model(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"학습 모델을 찾을 수 없습니다: {model_path}. "
            "먼저 python train_model.py를 실행해 주세요."
        )
    artifact = joblib.load(model_path)
    required_keys = {
        "model",
        "station_ids",
        "congestion_thresholds",
        "metrics",
    }
    if not isinstance(artifact, dict) or not required_keys.issubset(artifact):
        raise ValueError(f"모델 파일 형식이 올바르지 않습니다: {model_path}")
    return artifact


def predict_rentals(
    artifact: dict[str, Any],
    station_id: str,
    day: str,
    hour: int,
    temperature_c: float,
    precipitation_mm: float,
    wind_speed_ms: float,
) -> float:
    if station_id not in artifact["station_ids"]:
        raise ValueError(
            "이 모델에서 예측할 수 없는 대여소입니다. "
            "학습 데이터에서 대여량이 많은 대여소만 지원합니다."
        )
    if not 0 <= hour <= 23:
        raise ValueError("시간은 0부터 23까지 입력해야 합니다.")
    if precipitation_mm < 0 or wind_speed_ms < 0:
        raise ValueError("강수량과 풍속은 음수일 수 없습니다.")
    input_row = pd.DataFrame(
        [
            {
                "station_id": station_id,
                "month": str(pd.Timestamp(day).month),
                "day_of_week": str(pd.Timestamp(day).day_of_week),
                "hour": str(hour),
                "temperature_c": temperature_c,
                "precipitation_mm": precipitation_mm,
                "wind_speed_ms": wind_speed_ms,
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    return max(0.0, float(artifact["model"].predict(input_row)[0]))


def required_bikes(predicted_rentals: float, current_bikes: int, reserve_rate: float) -> int:
    if current_bikes < 0:
        raise ValueError("현재 자전거 수는 음수일 수 없습니다.")
    if not math.isfinite(predicted_rentals) or predicted_rentals < 0:
        raise ValueError("예상 대여량은 0 이상의 유한한 값이어야 합니다.")
    if not math.isfinite(reserve_rate) or reserve_rate < 0:
        raise ValueError("예비율은 음수일 수 없습니다.")
    target_stock = math.ceil(predicted_rentals * (1 + reserve_rate))
    return max(0, target_stock - current_bikes)


def congestion_level(predicted_rentals: float, p50: float, p85: float) -> str:
    if predicted_rentals <= p50:
        return "여유"
    if predicted_rentals <= p85:
        return "보통"
    return "혼잡"
