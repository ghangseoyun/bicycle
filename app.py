from __future__ import annotations

import math
from datetime import date

from bike_sharing import (
    MODEL_PATH,
    congestion_level,
    load_model,
    predict_rentals,
    required_bikes,
)


def _read_weather_and_time(artifact: dict) -> tuple[str, str, int, float, float, float]:
    station_ids = artifact["station_ids"]
    print(f"학습된 대여소 번호 예시: {', '.join(station_ids[:10])}")
    station_id = input("대여소 번호: ").strip()
    if station_id not in station_ids:
        raise ValueError("학습된 대여소 번호 중에서 선택해 주세요.")

    day = input("예측 날짜 (YYYY-MM-DD): ").strip()
    date.fromisoformat(day)
    hour = int(input("예측 시간 (0-23): ").strip())
    temperature_c = float(input("기온 (°C): ").strip())
    precipitation_mm = float(input("강수량 (mm): ").strip())
    wind_speed_ms = float(input("풍속 (m/s): ").strip())
    return station_id, day, hour, temperature_c, precipitation_mm, wind_speed_ms


def _forecast(artifact: dict, values: tuple) -> float:
    station_id, day, hour, temperature_c, precipitation_mm, wind_speed_ms = values
    return predict_rentals(
        artifact,
        station_id,
        day,
        hour,
        temperature_c,
        precipitation_mm,
        wind_speed_ms,
    )


def main() -> None:
    artifact = load_model(MODEL_PATH)
    print("서울 따릉이 대여량 예측")
    print(
        "학습 데이터 평가: "
        f"R²={artifact['metrics']['r2']:.3f}, "
        f"MAE={artifact['metrics']['mae']:.2f}대"
    )

    while True:
        print("\n1. 날씨별 예상 대여량")
        print("2. 대여소 필요 자전거 대수")
        print("3. 혼잡도 판정")
        print("0. 종료")
        choice = input("기능 선택: ").strip()
        if choice == "0":
            return
        if choice not in {"1", "2", "3"}:
            print("1, 2, 3 또는 0을 입력해 주세요.")
            continue

        try:
            values = _read_weather_and_time(artifact)
            predicted = _forecast(artifact, values)
            station_id = values[0]
            if choice == "1":
                print(f"예상 대여량: 약 {predicted:.1f}대")
            elif choice == "2":
                current_bikes = int(input("현재 대여소에 있는 자전거 수: ").strip())
                reserve_percent = float(input("예비율 (%) [기본 20]: ").strip() or "20")
                additional = required_bikes(
                    predicted, current_bikes, reserve_percent / 100
                )
                target = math.ceil(predicted * (1 + reserve_percent / 100))
                print(f"예상 수요와 예비분을 포함한 권장 보유량: {target}대")
                print(f"추가 배치 권장 대수: {additional}대")
            else:
                thresholds = artifact["congestion_thresholds"][station_id]
                level = congestion_level(
                    predicted, thresholds["p50"], thresholds["p85"]
                )
                print(
                    f"혼잡도: {level} "
                    f"(해당 대여소의 학습 데이터 p50={thresholds['p50']:.1f}대, "
                    f"p85={thresholds['p85']:.1f}대 기준)"
                )
        except (ValueError, KeyError) as error:
            print(f"입력 오류: {error}")


if __name__ == "__main__":
    main()
