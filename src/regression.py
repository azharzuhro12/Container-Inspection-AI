"""Damage Severity Regression Module (0-100 score & damage area ratio).

Combines geometric detection features (damage area ratios, per-class counts,
detection confidences) with OpenCV HSV rust & surface texture features to train
and serve Ridge, RandomForest, and LightGBM regression models.

Suitability classification (PRD FR-05):
- 0  - 20 : Layak Muat
- 21 - 50 : Perlu Inspeksi Manual
- > 50    : Tidak Layak Muat
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.detection import Detection
from src.preprocessing import compute_hsv_rust_features

try:
    from lightgbm import LGBMRegressor

    HAS_LIGHTGBM = True
except ImportError:  # pragma: no cover
    HAS_LIGHTGBM = False

DAMAGE_CLASSES: Tuple[str, ...] = (
    "dent",
    "rust",
    "hole",
    "structural_damage",
    "scratch",
)

CLASS_SEVERITY_WEIGHTS: Dict[str, float] = {
    "dent": 1.2,
    "rust": 1.0,
    "hole": 2.5,
    "structural_damage": 3.0,
    "scratch": 0.5,
}

FEATURE_NAMES: Tuple[str, ...] = (
    "total_damage_area_ratio",
    "weighted_damage_area_ratio",
    "damage_count_total",
    "count_dent",
    "count_rust",
    "count_hole",
    "count_structural_damage",
    "count_scratch",
    "mean_confidence",
    "max_confidence",
    "hsv_rust_ratio",
    "hsv_rust_mean_sat",
    "hsv_rust_mean_val",
    "texture_edge_density",
    "texture_roughness",
)


@dataclass
class SeverityPrediction:
    """Output of the severity regression branch."""

    severity_score: float
    damage_area_ratio_pct: float
    suitability_status: str
    features: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity_score": round(float(self.severity_score), 2),
            "damage_area_ratio_pct": round(float(self.damage_area_ratio_pct), 2),
            "suitability_status": self.suitability_status,
            "features": {k: round(float(v), 6) for k, v in self.features.items()},
        }


def classify_suitability(severity_score: float) -> str:
    """Map calibrated severity score (0-100) to operational stowage recommendation."""
    score = float(np.clip(severity_score, 0.0, 100.0))
    if score <= 20.0:
        return "Layak Muat"
    if score <= 50.0:
        return "Perlu Inspeksi Manual"
    return "Tidak Layak Muat"


def extract_severity_features(
    image_bgr: np.ndarray,
    detections: Sequence[Detection],
    container_area_px: Optional[float] = None,
) -> Dict[str, float]:
    """Build the 15-dimensional feature dictionary from detections and OpenCV HSV stats."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty or None.")

    h, w = image_bgr.shape[:2]
    ref_area = float(container_area_px) if container_area_px and container_area_px > 0 else float(h * w)

    damage_dets = [d for d in detections if not d.is_bic]

    counts: Dict[str, int] = {cls: 0 for cls in DAMAGE_CLASSES}
    total_area_px = 0.0
    weighted_area_px = 0.0
    confs: List[float] = []

    for det in damage_dets:
        cls = det.class_name.lower()
        area = det.effective_area_px
        weight = CLASS_SEVERITY_WEIGHTS.get(cls, 1.0)
        total_area_px += area
        weighted_area_px += area * weight
        confs.append(float(det.confidence))
        if cls in counts:
            counts[cls] += 1

    total_area_ratio = float(np.clip(total_area_px / ref_area, 0.0, 1.0))
    weighted_area_ratio = float(np.clip(weighted_area_px / ref_area, 0.0, 2.0))
    mean_conf = float(np.mean(confs)) if confs else 0.0
    max_conf = float(np.max(confs)) if confs else 0.0

    hsv_feats = compute_hsv_rust_features(image_bgr)

    return {
        "total_damage_area_ratio": round(total_area_ratio, 6),
        "weighted_damage_area_ratio": round(weighted_area_ratio, 6),
        "damage_count_total": float(len(damage_dets)),
        "count_dent": float(counts["dent"]),
        "count_rust": float(counts["rust"]),
        "count_hole": float(counts["hole"]),
        "count_structural_damage": float(counts["structural_damage"]),
        "count_scratch": float(counts["scratch"]),
        "mean_confidence": round(mean_conf, 6),
        "max_confidence": round(max_conf, 6),
        "hsv_rust_ratio": hsv_feats["hsv_rust_ratio"],
        "hsv_rust_mean_sat": hsv_feats["hsv_rust_mean_sat"],
        "hsv_rust_mean_val": hsv_feats["hsv_rust_mean_val"],
        "texture_edge_density": hsv_feats["texture_edge_density"],
        "texture_roughness": hsv_feats["texture_roughness"],
    }


def compute_ground_truth_severity(features: Dict[str, float]) -> float:
    """Transparent physics/geometry-informed severity target formula (0-100).

    Used when public damage datasets lack manual severity annotations:
    - Weighted damage area ratio drives the primary severity magnitude.
    - Critical integrity defects (`hole`, `structural_damage`) add non-linear risk
      penalties because water ingress or frame bending directly compromises
      maritime stowage safety.
    - OpenCV HSV rust ratio and surface roughness reflect corrosion spread even
      beyond discrete bounding boxes.
    """
    weighted_area = features.get("weighted_damage_area_ratio", 0.0)
    total_area = features.get("total_damage_area_ratio", 0.0)
    count_hole = features.get("count_hole", 0.0)
    count_struct = features.get("count_structural_damage", 0.0)
    count_dent = features.get("count_dent", 0.0)
    count_rust = features.get("count_rust", 0.0)
    hsv_rust = features.get("hsv_rust_ratio", 0.0)
    roughness = features.get("texture_roughness", 0.0)

    # Smooth saturating area component (0..62 pts)
    area_component = 62.0 * (1.0 - np.exp(-5.5 * weighted_area))
    # Critical defect penalty (holes & structural damage)
    critical_penalty = min(35.0, 14.0 * count_hole + 18.0 * count_struct)
    # Moderate defect count contribution
    minor_penalty = min(14.0, 2.5 * count_dent + 1.8 * count_rust)
    # Visual corrosion & surface degradation via OpenCV HSV
    visual_corrosion = min(18.0, 45.0 * hsv_rust + 4.0 * roughness * min(1.0, total_area * 10.0 + hsv_rust * 5.0))

    raw_score = area_component + critical_penalty + minor_penalty + visual_corrosion
    return float(np.clip(raw_score, 0.0, 100.0))


def features_to_vector(features: Dict[str, float]) -> np.ndarray:
    """Convert feature dictionary to ordered 1D float64 vector matching FEATURE_NAMES."""
    return np.array([float(features.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float64)


class SeverityRegressor:
    """Trainable regression wrapper for container damage severity estimation."""

    def __init__(self, model_type: str = "lightgbm", random_state: int = 42) -> None:
        self.model_type = model_type.lower()
        self.random_state = int(random_state)
        self.model = self._build_model(self.model_type, self.random_state)
        self.is_fitted = False

    @staticmethod
    def _build_model(model_type: str, random_state: int) -> Any:
        if model_type == "ridge":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("reg", Ridge(alpha=1.0, random_state=random_state)),
                ]
            )
        if model_type == "random_forest":
            return RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            )
        if model_type == "lightgbm":
            if HAS_LIGHTGBM:
                return LGBMRegressor(
                    n_estimators=250,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=random_state,
                    verbose=-1,
                )
            return RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                random_state=random_state,
                n_jobs=-1,
            )
        raise ValueError(f"Unsupported model_type: {model_type!r}. Choose ridge, random_forest, or lightgbm.")

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray | Sequence[float]) -> "SeverityRegressor":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        self.model.fit(X_arr, y_arr)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("SeverityRegressor must be fitted or loaded before calling predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        preds = self.model.predict(X_arr)
        return np.clip(np.asarray(preds, dtype=np.float64), 0.0, 100.0)

    def predict_one(self, features: Dict[str, float]) -> SeverityPrediction:
        area_pct = float(features.get("total_damage_area_ratio", 0.0)) * 100.0
        if self.is_fitted:
            vec = features_to_vector(features).reshape(1, -1)
            score = float(self.predict(vec)[0])
        else:
            score = compute_ground_truth_severity(features)
        return SeverityPrediction(
            severity_score=round(score, 2),
            damage_area_ratio_pct=round(area_pct, 2),
            suitability_status=classify_suitability(score),
            features=features,
        )

    def evaluate(
        self,
        X_test: np.ndarray | pd.DataFrame,
        y_test: np.ndarray | Sequence[float],
    ) -> Dict[str, float]:
        y_true = np.asarray(y_test, dtype=np.float64)
        y_pred = self.predict(X_test)
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        r2 = float(r2_score(y_true, y_pred))
        return {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
        }

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": self.model_type,
            "random_state": self.random_state,
            "feature_names": list(FEATURE_NAMES),
            "model": self.model,
        }
        joblib.dump(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "SeverityRegressor":
        payload = joblib.load(Path(path))
        instance = cls(
            model_type=payload.get("model_type", "lightgbm"),
            random_state=payload.get("random_state", 42),
        )
        instance.model = payload["model"]
        instance.is_fitted = True
        return instance


def generate_synthetic_regression_dataset(
    n_samples: int = 800,
    seed: int = 42,
    noise_std: float = 2.0,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Generate a realistic maritime container feature dataset for baseline training & testing."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []
    targets: List[float] = []

    for _ in range(n_samples):
        # Mix of clean (20%), minor (35%), moderate (25%), and severe (20%) containers
        regime = rng.choice(["clean", "minor", "moderate", "severe"], p=[0.20, 0.35, 0.25, 0.20])

        if regime == "clean":
            c_dent, c_rust, c_hole, c_struct, c_scratch = 0, 0, 0, 0, int(rng.binomial(1, 0.25))
            area_ratio = float(rng.uniform(0.0, 0.008)) if c_scratch else 0.0
            hsv_rust = float(rng.uniform(0.0, 0.015))
            roughness = float(rng.uniform(0.05, 0.20))
        elif regime == "minor":
            c_dent = int(rng.integers(0, 3))
            c_rust = int(rng.integers(0, 3))
            c_hole, c_struct = 0, 0
            c_scratch = int(rng.integers(0, 3))
            area_ratio = float(rng.uniform(0.005, 0.055))
            hsv_rust = float(rng.uniform(0.01, 0.08))
            roughness = float(rng.uniform(0.15, 0.45))
        elif regime == "moderate":
            c_dent = int(rng.integers(1, 4))
            c_rust = int(rng.integers(1, 5))
            c_hole = int(rng.binomial(1, 0.35))
            c_struct = int(rng.binomial(1, 0.15))
            c_scratch = int(rng.integers(0, 3))
            area_ratio = float(rng.uniform(0.045, 0.16))
            hsv_rust = float(rng.uniform(0.05, 0.22))
            roughness = float(rng.uniform(0.30, 0.70))
        else:
            c_dent = int(rng.integers(1, 5))
            c_rust = int(rng.integers(2, 6))
            c_hole = int(rng.integers(1, 3))
            c_struct = int(rng.integers(0, 3))
            c_scratch = int(rng.integers(0, 3))
            area_ratio = float(rng.uniform(0.14, 0.48))
            hsv_rust = float(rng.uniform(0.15, 0.45))
            roughness = float(rng.uniform(0.55, 0.95))

        total_count = c_dent + c_rust + c_hole + c_struct + c_scratch
        if total_count == 0:
            weighted_ratio = 0.0
            mean_conf, max_conf = 0.0, 0.0
        else:
            avg_weight = (
                c_dent * CLASS_SEVERITY_WEIGHTS["dent"]
                + c_rust * CLASS_SEVERITY_WEIGHTS["rust"]
                + c_hole * CLASS_SEVERITY_WEIGHTS["hole"]
                + c_struct * CLASS_SEVERITY_WEIGHTS["structural_damage"]
                + c_scratch * CLASS_SEVERITY_WEIGHTS["scratch"]
            ) / float(total_count)
            weighted_ratio = float(np.clip(area_ratio * avg_weight, 0.0, 2.0))
            mean_conf = float(rng.uniform(0.55, 0.92))
            max_conf = float(np.clip(mean_conf + rng.uniform(0.02, 0.08), 0.0, 0.99))

        feat = {
            "total_damage_area_ratio": round(area_ratio, 6),
            "weighted_damage_area_ratio": round(weighted_ratio, 6),
            "damage_count_total": float(total_count),
            "count_dent": float(c_dent),
            "count_rust": float(c_rust),
            "count_hole": float(c_hole),
            "count_structural_damage": float(c_struct),
            "count_scratch": float(c_scratch),
            "mean_confidence": round(mean_conf, 6),
            "max_confidence": round(max_conf, 6),
            "hsv_rust_ratio": round(hsv_rust, 6),
            "hsv_rust_mean_sat": round(float(rng.uniform(0.35, 0.85)) if hsv_rust > 0.01 else 0.0, 6),
            "hsv_rust_mean_val": round(float(rng.uniform(0.25, 0.70)) if hsv_rust > 0.01 else 0.0, 6),
            "texture_edge_density": round(float(rng.uniform(0.03, 0.30)), 6),
            "texture_roughness": round(roughness, 6),
        }

        base_target = compute_ground_truth_severity(feat)
        noisy_target = float(np.clip(base_target + rng.normal(0.0, noise_std), 0.0, 100.0))
        rows.append(feat)
        targets.append(noisy_target)

    df = pd.DataFrame(rows, columns=list(FEATURE_NAMES))
    return df, np.array(targets, dtype=np.float64)


def run_regression_experiments(
    output_model_path: str | Path = "weights/severity_model.joblib",
    experiments_dir: str | Path = "experiments",
    n_samples: int = 800,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train and compare Ridge, RandomForest, and LightGBM; save best model & artifacts."""
    exp_dir = Path(experiments_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    df_X, y = generate_synthetic_regression_dataset(n_samples=n_samples, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        df_X.values, y, test_size=0.2, random_state=seed
    )

    model_types = ["ridge", "random_forest", "lightgbm"]
    results_rows: List[Dict[str, Any]] = []
    best_model: Optional[SeverityRegressor] = None
    best_mae = float("inf")
    best_preds: Optional[np.ndarray] = None

    for mtype in model_types:
        reg = SeverityRegressor(model_type=mtype, random_state=seed)
        reg.fit(X_train, y_train)
        metrics = reg.evaluate(X_test, y_test)
        row = {"model": mtype, **metrics}
        results_rows.append(row)

        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            best_model = reg
            best_preds = reg.predict(X_test)

    assert best_model is not None and best_preds is not None
    saved_path = best_model.save(output_model_path)

    comparison_df = pd.DataFrame(results_rows).sort_values("mae")
    csv_path = exp_dir / "regression_comparison.csv"
    comparison_df.to_csv(csv_path, index=False)

    summary = {
        "best_model": best_model.model_type,
        "best_mae": best_mae,
        "model_path": str(saved_path),
        "comparison": results_rows,
    }
    (exp_dir / "regression_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save Predicted vs Actual scatter plot (PRD Section 11 mitigation)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 5.0))
        ax.scatter(y_test, best_preds, alpha=0.65, edgecolors="k", linewidths=0.4, label=best_model.model_type)
        ax.plot([0, 100], [0, 100], "r--", linewidth=1.5, label="Ideal (y = x)")
        ax.set_xlabel("Actual Severity Score (0–100)")
        ax.set_ylabel("Predicted Severity Score (0–100)")
        ax.set_title(f"Severity Regression: Predicted vs Actual ({best_model.model_type}, MAE={best_mae:.2f})")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(exp_dir / "severity_pred_vs_actual.png", dpi=150)
        plt.close(fig)
    except Exception:
        pass

    return summary


if __name__ == "__main__":
    summary = run_regression_experiments()
    print(json.dumps(summary, indent=2))

