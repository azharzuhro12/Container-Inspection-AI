"""Unit tests for severity feature extraction, regression models, and suitability mapping (PRD FR-05)."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src.detection import Detection
from src.regression import (
    FEATURE_NAMES,
    SeverityRegressor,
    classify_suitability,
    compute_ground_truth_severity,
    extract_severity_features,
    generate_synthetic_regression_dataset,
)


class TestSuitabilityClassification:
    def test_thresholds(self) -> None:
        assert classify_suitability(0.0) == "Layak Muat"
        assert classify_suitability(20.0) == "Layak Muat"
        assert classify_suitability(20.1) == "Perlu Inspeksi Manual"
        assert classify_suitability(50.0) == "Perlu Inspeksi Manual"
        assert classify_suitability(50.1) == "Tidak Layak Muat"
        assert classify_suitability(100.0) == "Tidak Layak Muat"


class TestFeatureExtraction:
    def test_clean_container_features(self) -> None:
        img = np.full((200, 300, 3), (140, 90, 40), dtype=np.uint8)
        feats = extract_severity_features(img, detections=[])
        assert set(feats.keys()) == set(FEATURE_NAMES)
        assert feats["total_damage_area_ratio"] == 0.0
        assert feats["damage_count_total"] == 0.0
        assert feats["hsv_rust_ratio"] == 0.0

    def test_rust_and_hole_increase_severity(self) -> None:
        clean_img = np.full((200, 300, 3), (140, 90, 40), dtype=np.uint8)
        rusty_img = clean_img.copy()
        # Paint a reddish-orange rust patch in BGR
        rusty_img[40:140, 60:200] = (20, 70, 175)

        dets = [
            Detection("rust", 1, 0.88, (60.0, 40.0, 200.0, 140.0)),
            Detection("hole", 2, 0.91, (10.0, 10.0, 60.0, 60.0)),
            Detection("bic_code", 5, 0.95, (200.0, 10.0, 290.0, 40.0)),  # Must be ignored by damage count
        ]

        f_clean = extract_severity_features(clean_img, [])
        f_damaged = extract_severity_features(rusty_img, dets)

        assert f_damaged["damage_count_total"] == 2.0
        assert f_damaged["count_rust"] == 1.0
        assert f_damaged["count_hole"] == 1.0
        assert f_damaged["hsv_rust_ratio"] > 0.15
        assert compute_ground_truth_severity(f_damaged) > compute_ground_truth_severity(f_clean) + 30.0


class TestSeverityRegressor:
    @pytest.mark.parametrize("model_type", ["ridge", "random_forest", "lightgbm"])
    def test_train_evaluate_and_meet_kpi(self, model_type: str, tmp_path: Path) -> None:
        df_X, y = generate_synthetic_regression_dataset(n_samples=400, seed=42, noise_std=1.5)
        X_train, X_test, y_train, y_test = train_test_split(
            df_X.values, y, test_size=0.2, random_state=42
        )

        reg = SeverityRegressor(model_type=model_type, random_state=42)
        reg.fit(X_train, y_train)
        metrics = reg.evaluate(X_test, y_test)

        # PRD KPI: MAE <= 8.0 points on 0-100 scale
        assert metrics["mae"] <= 8.0, f"{model_type} MAE too high: {metrics['mae']}"
        assert metrics["rmse"] <= 12.0

        # Persistence check (.joblib)
        model_file = tmp_path / f"{model_type}.joblib"
        reg.save(model_file)
        loaded = SeverityRegressor.load(model_file)

        sample_feats = df_X.iloc[0].to_dict()
        pred = loaded.predict_one(sample_feats)
        assert 0.0 <= pred.severity_score <= 100.0
        assert pred.suitability_status in {
            "Layak Muat",
            "Perlu Inspeksi Manual",
            "Tidak Layak Muat",
        }

