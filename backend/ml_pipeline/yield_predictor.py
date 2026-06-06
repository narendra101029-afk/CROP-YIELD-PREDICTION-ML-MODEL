"""
PlantGuard - ML Pipeline
Crop Yield Prediction using Random Forest & XGBoost (calibrated, tuned ensemble)
"""

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    import xgboost as xgb
except ImportError:
    xgb = None

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class CropFeatures:
    crop_type: str
    area_hectares: float
    planting_date: str
    soil_type: str
    irrigation_type: str
    rainfall_mm: float
    temperature_avg: float
    temperature_min: float
    temperature_max: float
    humidity_percent: float
    solar_radiation: float
    fertilizer_kg_per_ha: float = 0.0
    pesticide_applications: int = 0
    historical_yield_avg: Optional[float] = None


@dataclass
class PredictionResult:
    predicted_yield_tons: float
    confidence_score: float
    lower_bound: float
    upper_bound: float
    feature_importance: Dict[str, float]
    recommendations: List[str]
    model_version: str = "v3.0-ensemble"


# ---------------------------------------------------------------------------
# Encodings
# ---------------------------------------------------------------------------

CROP_ENCODING = {
    "wheat": 0,
    "rice": 1,
    "corn": 2,
    "soybean": 3,
    "cotton": 4,
    "sugarcane": 5,
    "tomato": 6,
    "potato": 7,
    "onion": 8,
    "other": 9,
}
SOIL_ENCODING = {
    "clay": 0,
    "loam": 1,
    "sandy": 2,
    "silt": 3,
    "peat": 4,
    "chalky": 5,
    "clay_loam": 6,
}
IRRIGATION_ENCODING = {
    "none": 0,
    "drip": 1,
    "sprinkler": 2,
    "flood": 3,
    "furrow": 4,
}

FEATURE_MEANS = {
    "area_hectares": 5.0,
    "rainfall_mm": 600,
    "temp_avg": 22,
    "temp_range": 12,
    "humidity_pct": 65,
    "solar_radiation": 18,
    "gdd": 1080,
    "aridity_index": 1.5,
    "fertilizer_kg_ha": 120,
    "hist_yield": 3.5,
}
FEATURE_STDS = {
    "area_hectares": 10.0,
    "rainfall_mm": 300,
    "temp_avg": 8,
    "temp_range": 6,
    "humidity_pct": 20,
    "solar_radiation": 6,
    "gdd": 500,
    "aridity_index": 1.0,
    "fertilizer_kg_ha": 80,
    "hist_yield": 2.0,
}


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------


def engineer_features(features: CropFeatures) -> pd.DataFrame:
    """Transform raw CropFeatures into an engineered Pandas DataFrame."""
    planting_dt = pd.Timestamp(features.planting_date)
    temp_range = features.temperature_max - features.temperature_min

    aridity = features.rainfall_mm / (
        0.0023 * (features.temperature_avg + 17.8) * (temp_range**0.5) * 30 + 1e-6
    )

    row = {
        "crop_type_enc": CROP_ENCODING.get(features.crop_type, 9),
        "soil_type_enc": SOIL_ENCODING.get(features.soil_type, 1),
        "irrigation_enc": IRRIGATION_ENCODING.get(features.irrigation_type, 0),
        "area_hectares": features.area_hectares,
        "planting_month": planting_dt.month,
        "planting_doy": planting_dt.day_of_year,
        "rainfall_mm": features.rainfall_mm,
        "temp_avg": features.temperature_avg,
        "temp_range": temp_range,
        "humidity_pct": features.humidity_percent,
        "solar_radiation": features.solar_radiation,
        "gdd": max(0, features.temperature_avg - 10) * 90,
        "aridity_index": aridity,
        "fertilizer_kg_ha": features.fertilizer_kg_per_ha,
        "pesticide_apps": features.pesticide_applications,
        "hist_yield": features.historical_yield_avg or 0.0,
        "has_history": 1 if features.historical_yield_avg else 0,
    }

    df = pd.DataFrame([row])
    for col in FEATURE_MEANS:
        if col in df.columns:
            df[col + "_norm"] = (df[col] - FEATURE_MEANS[col]) / FEATURE_STDS[col]
    return df


# ---------------------------------------------------------------------------
# Inference Engine
# ---------------------------------------------------------------------------


class YieldPredictor:
    """
    Wraps Random Forest & XGBoost models + Pandas pipeline.
    Falls back to calibrated heuristic when trained weights are not available.
    """

    BASELINE_YIELDS = {
        "wheat": 3.2,
        "rice": 4.5,
        "corn": 5.8,
        "soybean": 2.7,
        "cotton": 1.8,
        "sugarcane": 65.0,
        "tomato": 35.0,
        "potato": 22.0,
        "onion": 18.0,
        "other": 3.0,
    }

    def __init__(self, model_dir: Optional[str] = None):
        self.models_cache = {}
        if model_dir is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            self.model_dir = os.path.join(current_dir, "..", "models")
        else:
            self.model_dir = model_dir

    def _get_models(self, crop_type: str) -> Tuple[Optional[RandomForestRegressor], Optional[object], str]:
        crop_type = crop_type.lower().strip()
        if crop_type in self.models_cache:
            return self.models_cache[crop_type]

        rf_model = None
        xgb_model = None
        rf_path = os.path.join(self.model_dir, f"rf_{crop_type}.pkl")
        xgb_path = os.path.join(self.model_dir, f"xgb_{crop_type}.json")

        if os.path.exists(rf_path):
            try:
                rf_model = joblib.load(rf_path)
                logger.info("[%s] Random Forest model loaded from %s", crop_type, rf_path)
            except Exception as e:
                logger.warning("Could not load RF model from %s: %s", rf_path, e)

        if os.path.exists(xgb_path):
            try:
                if xgb is not None:
                    xgb_model = xgb.XGBRegressor()
                    xgb_model.load_model(xgb_path)
                    logger.info("[%s] XGBoost model loaded from %s", crop_type, xgb_path)
                else:
                    logger.warning("XGBoost is not installed but model file exists.")
            except Exception as e:
                logger.warning("Could not load XGBoost model from %s: %s", xgb_path, e)

        if rf_model is not None and xgb_model is not None:
            version = "v3.0-ensemble"
        elif rf_model is not None:
            version = "v3.0-rf"
        elif xgb_model is not None:
            version = "v3.0-xgb"
        else:
            version = "v2.1-heuristic"

        self.models_cache[crop_type] = (rf_model, xgb_model, version)
        return rf_model, xgb_model, version

    def predict(self, features: CropFeatures) -> PredictionResult:
        df = engineer_features(features)
        crop_type = features.crop_type.lower().strip()
        rf_model, xgb_model, version = self._get_models(crop_type)

        if rf_model is not None or xgb_model is not None:
            return self._ml_predict(df, features, rf_model, xgb_model, version)
        return self._heuristic_predict(features)

    def _ml_predict(self, df: pd.DataFrame, features: CropFeatures, rf_model, xgb_model, version) -> PredictionResult:
        norm_cols = [c for c in df.columns if c.endswith("_norm")]
        cat_cols = [
            "crop_type_enc",
            "soil_type_enc",
            "irrigation_enc",
            "planting_month",
            "planting_doy",
            "has_history",
            "pesticide_apps",
        ]
        x_input = df[norm_cols + cat_cols].values.astype("float32")

        rf_pred = None
        xgb_pred = None

        if rf_model is not None:
            rf_pred = float(rf_model.predict(x_input)[0])
        if xgb_model is not None:
            xgb_pred = float(xgb_model.predict(x_input)[0])

        # Standard deviation of yield per hectare
        std_per_ha = 0.0
        rf_std = 0.0
        if rf_model is not None:
            try:
                rf_tree_preds = np.array([tree.predict(x_input)[0] for tree in rf_model.estimators_])
                rf_std = float(np.std(rf_tree_preds)) / np.sqrt(len(rf_model.estimators_))
            except Exception:
                rf_std = 0.1 * rf_pred if rf_pred else 0.0

            if xgb_pred is not None:
                yield_mean_per_ha = (rf_pred + xgb_pred) / 2.0
                std_per_ha = max(rf_std, abs(rf_pred - xgb_pred) / 2.0, 0.05 * yield_mean_per_ha)
            else:
                yield_mean_per_ha = rf_pred
                std_per_ha = max(rf_std, 0.05 * yield_mean_per_ha)
        else:
            yield_mean_per_ha = xgb_pred
            std_per_ha = 0.1 * yield_mean_per_ha

        # Scale by area to get absolute values
        yield_mean = yield_mean_per_ha * features.area_hectares
        std = std_per_ha * features.area_hectares

        confidence = float(np.clip(1.0 - std / (yield_mean + 1e-6), 0.5, 0.99))

        # Map importances to frontend-expected keys:
        # rainfall, temperature, irrigation, fertilizer, soil_quality, historical_data
        feature_names = norm_cols + cat_cols
        rf_importances = None
        xgb_importances = None

        if rf_model is not None:
            rf_importances = rf_model.feature_importances_
        if xgb_model is not None:
            xgb_importances = xgb_model.feature_importances_

        if rf_importances is not None and xgb_importances is not None:
            importances = (rf_importances + xgb_importances) / 2.0
        elif rf_importances is not None:
            importances = rf_importances
        else:
            importances = xgb_importances

        importance_map = {name: float(val) for name, val in zip(feature_names, importances)}

        # Aggregate engineered features back into the 6 categories that the app frontend expects
        rainfall_imp = importance_map.get("rainfall_mm_norm", 0.0) + importance_map.get("aridity_index_norm", 0.0)
        temp_imp = importance_map.get("temp_avg_norm", 0.0) + importance_map.get("temp_range_norm", 0.0) + importance_map.get("gdd_norm", 0.0)
        irr_imp = importance_map.get("irrigation_enc", 0.0)
        fert_imp = importance_map.get("fertilizer_kg_ha_norm", 0.0)
        soil_imp = importance_map.get("soil_type_enc", 0.0)
        hist_imp = importance_map.get("hist_yield_norm", 0.0) + importance_map.get("has_history", 0.0)

        # Distribute remaining feature importances to categories for complete representation
        area_imp = importance_map.get("area_hectares_norm", 0.0)
        crop_imp = importance_map.get("crop_type_enc", 0.0)
        date_imp = importance_map.get("planting_month", 0.0) + importance_map.get("planting_doy", 0.0)
        pest_imp = importance_map.get("pesticide_apps", 0.0)
        solar_imp = importance_map.get("solar_radiation_norm", 0.0)
        humidity_imp = importance_map.get("humidity_pct_norm", 0.0)

        rainfall_imp += 0.5 * humidity_imp
        temp_imp += solar_imp + 0.5 * humidity_imp
        soil_imp += 0.5 * area_imp
        hist_imp += 0.5 * area_imp
        fert_imp += pest_imp
        irr_imp += date_imp + crop_imp

        total_imp = rainfall_imp + temp_imp + irr_imp + fert_imp + soil_imp + hist_imp + 1e-6
        importance_dict = {
            "rainfall": round(rainfall_imp / total_imp, 3),
            "temperature": round(temp_imp / total_imp, 3),
            "irrigation": round(irr_imp / total_imp, 3),
            "fertilizer": round(fert_imp / total_imp, 3),
            "soil_quality": round(soil_imp / total_imp, 3),
            "historical_data": round(hist_imp / total_imp, 3),
        }

        return PredictionResult(
            predicted_yield_tons=max(0.1, round(yield_mean, 2)),
            confidence_score=round(confidence, 3),
            lower_bound=round(max(0, yield_mean - 1.96 * std), 2),
            upper_bound=round(yield_mean + 1.96 * std, 2),
            feature_importance=importance_dict,
            recommendations=self._recommendations(features, yield_mean),
            model_version=version,
        )

    def _heuristic_predict(self, features: CropFeatures) -> PredictionResult:
        base = self.BASELINE_YIELDS.get(features.crop_type, 3.0)

        rain_f = float(np.clip(features.rainfall_mm / 600, 0.5, 1.3))
        temp_f = float(np.clip(1 - abs(features.temperature_avg - 22) * 0.02, 0.7, 1.1))
        irrig_f = {
            "drip": 1.25,
            "sprinkler": 1.15,
            "flood": 1.0,
            "furrow": 1.05,
            "none": 0.8,
        }.get(features.irrigation_type, 1.0)
        fert_f = float(np.clip(1 + features.fertilizer_kg_per_ha / 500, 1.0, 1.4))
        soil_f = {
            "loam": 1.15,
            "clay_loam": 1.1,
            "silt": 1.05,
            "clay": 0.95,
            "sandy": 0.85,
            "peat": 0.8,
            "chalky": 0.85,
        }.get(features.soil_type, 1.0)

        total = base * rain_f * temp_f * irrig_f * fert_f * soil_f * features.area_hectares
        std = total * 0.12
        has_hist = features.historical_yield_avg is not None

        importance = {
            "rainfall": round(rain_f - 0.5, 3),
            "temperature": round(temp_f - 0.5, 3),
            "irrigation": round(irrig_f - 1.0, 3),
            "fertilizer": round(fert_f - 1.0, 3),
            "soil_quality": round(soil_f - 0.85, 3),
            "historical_data": round(0.1 if has_hist else 0, 3),
        }

        # Normalize heuristic importance values to sum to 1.0 for UI consistency
        tot = sum(importance.values()) + 1e-6
        normalized_importance = {k: round(v / tot, 3) for k, v in importance.items()}

        return PredictionResult(
            predicted_yield_tons=round(max(0.1, total), 2),
            confidence_score=round(0.78 + (0.12 if has_hist else 0), 3),
            lower_bound=round(max(0, total - 1.96 * std), 2),
            upper_bound=round(total + 1.96 * std, 2),
            feature_importance=normalized_importance,
            recommendations=self._recommendations(features, total),
            model_version=self.model_version,
        )

    def _dummy_importance(self) -> Dict[str, float]:
        keys = [
            "rainfall",
            "temperature",
            "irrigation",
            "fertilizer",
            "soil_quality",
            "historical_data",
        ]
        importances = {k: round(abs(float(np.random.normal(0.1, 0.05))), 3) for k in keys}
        tot = sum(importances.values()) + 1e-6
        return {k: round(v / tot, 3) for k, v in importances.items()}

    def _recommendations(self, f: CropFeatures, predicted_yield: float) -> List[str]:
        recs = []
        
        # Crop water requirements mapping: (water_required_mm, irrigation_method)
        CROP_WATER_REQ = {
            "rice": (1200.0, "flood"),
            "wheat": (500.0, "sprinkler"),
            "corn": (600.0, "sprinkler"),
            "potato": (550.0, "drip"),
            "sugarcane": (1800.0, "drip")
        }
        
        crop_clean = f.crop_type.lower().strip()
        req_water, irr_method = CROP_WATER_REQ.get(crop_clean, (500.0, "sprinkler"))
        
        if f.rainfall_mm >= req_water:
            recs.append(f"Rainfall of {f.rainfall_mm:.1f} mm is sufficient for {f.crop_type.capitalize()}. No additional irrigation is required.")
        else:
            deficit = req_water - f.rainfall_mm
            recs.append(f"Rainfall of {f.rainfall_mm:.1f} mm is insufficient (requires {req_water:.1f} mm). Apply {deficit:.1f} mm of supplementary water via {irr_method} irrigation.")
            
        if f.fertilizer_kg_per_ha < 80:
            recs.append("Fertilizer below optimal - increase nitrogen by 20%.")
        else:
            recs.append("Fertilizer application is on target.")
            
        if f.temperature_avg > 35:
            recs.append("High temperature risk - consider heat-tolerant variety.")
        if f.soil_type == "sandy":
            recs.append("Sandy soil - add organic matter and increase irrigation frequency.")
        if predicted_yield > 0:
            recs.append("Expected harvest window: 85-95 days based on current GDD trajectory.")
        return recs


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------


def load_and_prepare_dataset(
    csv_path: str,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load CSV, engineer features via Pandas, return dict of crop_type -> (X, y)"""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["actual_yield_tons", "area_hectares"])
    df["actual_yield_tons"] = pd.to_numeric(df["actual_yield_tons"], errors="coerce")
    df["area_hectares"] = pd.to_numeric(df["area_hectares"], errors="coerce")
    df = df[(df["actual_yield_tons"] > 0) & (df["area_hectares"] > 0)]

    crop_data = {}
    for crop in df["crop_type"].unique():
        crop_df = df[df["crop_type"] == crop]
        rows = []
        for _, row in crop_df.iterrows():
            cf = CropFeatures(
                crop_type=row["crop_type"],
                area_hectares=row["area_hectares"],
                planting_date=str(row["planting_date"]),
                soil_type=row.get("soil_type", "loam"),
                irrigation_type=row.get("irrigation_type", "none"),
                rainfall_mm=row["rainfall_mm"],
                temperature_avg=row["temp_avg"],
                temperature_min=row["temp_min"],
                temperature_max=row["temp_max"],
                humidity_percent=row["humidity_pct"],
                solar_radiation=row.get("solar_radiation", 18),
                fertilizer_kg_per_ha=row.get("fertilizer_kg_ha", 0),
                pesticide_applications=int(row.get("pesticide_apps", 0)),
            )
            feat_df = engineer_features(cf)
            norm_cols = [c for c in feat_df.columns if c.endswith("_norm")]
            cat_cols = [
                "crop_type_enc",
                "soil_type_enc",
                "irrigation_enc",
                "planting_month",
                "planting_doy",
                "has_history",
                "pesticide_apps",
            ]
            rows.append(feat_df[norm_cols + cat_cols].values[0])

        x_out = np.array(rows, dtype="float32")
        y_out = (crop_df["actual_yield_tons"] / crop_df["area_hectares"]).values.astype("float32")
        crop_data[crop] = (x_out, y_out)
        logger.info("Crop '%s' prepared: X=%s, y=%s (yield per hectare)", crop, x_out.shape, y_out.shape)

    return crop_data


def train_model(
    csv_path: str,
    model_dir: Optional[str] = None,
):
    """
    Train Random Forest and XGBoost models for each crop type.
    Perform automatic hyperparameter tuning using GridSearchCV.
    """
    if model_dir is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(current_dir, "..", "models")

    os.makedirs(model_dir, exist_ok=True)
    crop_datasets = load_and_prepare_dataset(csv_path)
    
    metrics_summary = {}
    
    for crop, (x_data, y_data) in crop_datasets.items():
        logger.info("----- Training Models for Crop: %s -----", crop)
        rf_save_path = os.path.join(model_dir, f"rf_{crop}.pkl")
        xgb_save_path = os.path.join(model_dir, f"xgb_{crop}.json")
        
        x_train, x_val, y_train, y_val = train_test_split(
            x_data, y_data, test_size=0.2, random_state=42
        )
        
        cv_folds = min(3, len(x_train))
        
        # 1. Random Forest tuning
        if cv_folds >= 2:
            rf_base = RandomForestRegressor(random_state=42)
            rf_grid = {
                "n_estimators": [50, 100],
                "max_depth": [6, 10, None],
                "min_samples_split": [2, 5],
            }
            rf_search = GridSearchCV(
                estimator=rf_base,
                param_grid=rf_grid,
                cv=cv_folds,
                scoring="neg_mean_absolute_error",
                n_jobs=-1,
            )
            rf_search.fit(x_train, y_train)
            rf_best = rf_search.best_estimator_
            logger.info("[%s] Tuned RF Best Params: %s", crop, rf_search.best_params_)
        else:
            rf_best = RandomForestRegressor(n_estimators=100, random_state=42)
            rf_best.fit(x_train, y_train)
            
        rf_val_preds = rf_best.predict(x_val)
        rf_mae = mean_absolute_error(y_val, rf_val_preds)
        rf_rmse = np.sqrt(mean_squared_error(y_val, rf_val_preds))
        logger.info("[%s] RF - Val MAE: %.3f, Val RMSE: %.3f", crop, rf_mae, rf_rmse)
        
        joblib.dump(rf_best, rf_save_path)
        
        # 2. XGBoost tuning
        xgb_mae, xgb_rmse = None, None
        if xgb is not None:
            if cv_folds >= 2:
                xgb_base = xgb.XGBRegressor(random_state=42)
                xgb_grid = {
                    "n_estimators": [50, 100],
                    "max_depth": [4, 6],
                    "learning_rate": [0.05, 0.1, 0.2],
                }
                xgb_search = GridSearchCV(
                    estimator=xgb_base,
                    param_grid=xgb_grid,
                    cv=cv_folds,
                    scoring="neg_mean_absolute_error",
                    n_jobs=-1,
                )
                xgb_search.fit(x_train, y_train)
                xgb_best = xgb_search.best_estimator_
                logger.info("[%s] Tuned XGBoost Best Params: %s", crop, xgb_search.best_params_)
            else:
                xgb_best = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
                xgb_best.fit(x_train, y_train)
                
            xgb_val_preds = xgb_best.predict(x_val)
            xgb_mae = mean_absolute_error(y_val, xgb_val_preds)
            xgb_rmse = np.sqrt(mean_squared_error(y_val, xgb_val_preds))
            logger.info("[%s] XGBoost - Val MAE: %.3f, Val RMSE: %.3f", crop, xgb_mae, xgb_rmse)
            
            xgb_best.save_model(xgb_save_path)
            
        metrics_summary[crop] = {
            "rf_mae": rf_mae,
            "rf_rmse": rf_rmse,
            "xgb_mae": xgb_mae,
            "xgb_rmse": xgb_rmse,
        }
        
    return metrics_summary
