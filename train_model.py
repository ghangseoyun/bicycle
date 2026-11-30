from __future__ import annotations

import argparse
from pathlib import Path

from bike_sharing import MODEL_PATH, train_and_save


def main() -> None:
    parser = argparse.ArgumentParser(
        description="서울 따릉이 대여 이력과 시간별 날씨로 대여량 회귀 모델을 학습합니다."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).parent / "data" / "raw",
        help="압축을 푼 대여이력 CSV 파일 폴더",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_PATH,
        help="저장할 joblib 모델 파일 경로",
    )
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--top-stations", type=int, default=100)
    args = parser.parse_args()
    if args.top_stations < 1:
        parser.error("--top-stations는 1 이상이어야 합니다.")

    artifact = train_and_save(
        raw_dir=args.raw_dir,
        model_path=args.model_path,
        year=args.year,
        top_n_stations=args.top_stations,
    )
    print(f"모델 저장: {args.model_path}")
    print(f"지원 대여소: {len(artifact['station_ids'])}곳")
    print(f"평가 기준 시각: {artifact['cutoff']}")
    print(
        "평가 지표 (시간 순서 기준 테스트 데이터): "
        f"R²={artifact['metrics']['r2']:.3f}, "
        f"MAE={artifact['metrics']['mae']:.2f}대, "
        f"RMSE={artifact['metrics']['rmse']:.2f}대"
    )
    if artifact["metrics"]["r2"] < 0.8:
        print("알림: R²가 0.80 미만입니다. 보고서에 지표를 그대로 기재하고 개선하세요.")


if __name__ == "__main__":
    main()
