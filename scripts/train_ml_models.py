"""
PlantGuard - Preprocess Real Crop Dataset and Run Model Training
Preprocesses C:/Users/ASUS/Desktop/crop_yield.csv and fits tuned Random Forest and XGBoost.
"""

import os
import sys
import pandas as pd
import numpy as np

# Adjust path to import ml_pipeline
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ml_pipeline.yield_predictor import train_model

def preprocess_real_dataset(raw_csv_path: str, save_path: str = "cleaned_real_agri_data.csv"):
    """Preprocess real dataset and save to a temporary CSV matching pipeline inputs."""
    print(f"Loading real dataset from: {raw_csv_path}...")
    df = pd.read_csv(raw_csv_path)
    
    # 1. Map Crop -> crop_type (keeping only the 5 target Indian/North Indian crops)
    crop_mapping = {
        "rice": "rice",
        "wheat": "wheat",
        "maize": "corn",
        "potato": "potato",
        "sugarcane": "sugarcane"
    }
    df["crop_type"] = df["Crop"].apply(lambda x: crop_mapping.get(str(x).strip().lower()))
    df = df.dropna(subset=["crop_type"])
    
    # 2. Impute area_hectares (random uniform as it's not present in this dataset)
    np.random.seed(42)
    df["area_hectares"] = np.random.uniform(1.0, 15.0, size=len(df))
    
    # 3. Impute planting_date based on crop
    def get_planting_date(row):
        crop = str(row["crop_type"]).strip().lower()
        if crop in ("wheat", "potato"):
            return "2025-11-15"
        elif crop == "sugarcane":
            return "2025-10-15"
        else:
            return "2025-06-15"
    df["planting_date"] = df.apply(get_planting_date, axis=1)
    
    # 4. Map Soil_Type directly from the dataset
    df["soil_type"] = df["Soil_Type"].astype(str).str.strip().str.lower()
    
    # 5. Map Irrigation_Used to irrigation_type
    def get_irrigation_type(row):
        if not row["Irrigation_Used"]:
            return "none"
        crop = str(row["crop_type"]).strip().lower()
        irrigation_mapping = {
            "rice": "flood",
            "wheat": "sprinkler",
            "corn": "sprinkler",
            "potato": "drip",
            "sugarcane": "drip"
        }
        return irrigation_mapping.get(crop, "sprinkler")
    df["irrigation_type"] = df.apply(get_irrigation_type, axis=1)
    
    # 6. Map Rainfall_mm -> rainfall_mm
    df["rainfall_mm"] = pd.to_numeric(df["Rainfall_mm"], errors="coerce")
    
    # 7. Map Temperature_Celsius to temp_avg, temp_min, temp_max
    df["temp_avg"] = pd.to_numeric(df["Temperature_Celsius"], errors="coerce")
    df["temp_min"] = df["temp_avg"] - np.random.uniform(4.0, 8.0, size=len(df))
    df["temp_max"] = df["temp_avg"] + np.random.uniform(4.0, 8.0, size=len(df))
    
    # 8. Impute humidity based on crop
    def get_humidity(row):
        crop = str(row["crop_type"]).strip().lower()
        if crop in ("rice", "sugarcane"):
            return 75.0 + np.random.normal(0, 5.0)
        elif crop in ("wheat", "potato"):
            return 55.0 + np.random.normal(0, 5.0)
        else:
            return 65.0 + np.random.normal(0, 5.0)
    df["humidity_pct"] = df.apply(get_humidity, axis=1).clip(20.0, 100.0)
    
    # 9. Impute solar_radiation
    df["solar_radiation"] = 18.0 + np.random.normal(0, 1.0, size=len(df))
    
    # 10. Map Fertilizer_Used to fertilizer_kg_ha
    df["fertilizer_kg_ha"] = df["Fertilizer_Used"].apply(lambda x: 150.0 if x else 0.0)
    
    # 11. Impute pesticide_apps
    df["pesticide_apps"] = np.random.randint(0, 4, size=len(df))
    
    # 12. Map Yield_tons_per_hectare to actual_yield_tons
    df["actual_yield_tons"] = df["Yield_tons_per_hectare"] * df["area_hectares"]
    
    # Keep only the engineered columns we need for train_model
    needed_cols = [
        "crop_type", "area_hectares", "planting_date", "soil_type", "irrigation_type",
        "rainfall_mm", "temp_avg", "temp_min", "temp_max", "humidity_pct",
        "solar_radiation", "fertilizer_kg_ha", "pesticide_apps", "actual_yield_tons"
    ]
    
    cleaned_df = df[needed_cols].dropna()
    cleaned_df = cleaned_df[(cleaned_df["actual_yield_tons"] > 0) & (cleaned_df["area_hectares"] > 0)]
    
    cleaned_df.to_csv(save_path, index=False)
    print(f"Cleaned dataset shape: {cleaned_df.shape}")
    print(f"Preprocessed dataset saved to: {os.path.abspath(save_path)}")
    return save_path

if __name__ == "__main__":
    raw_csv = r"C:\Users\ASUS\Desktop\dataset2\crop_yield.csv"
    
    if not os.path.exists(raw_csv):
        print(f"Error: Raw dataset not found at {raw_csv}")
        sys.exit(1)
        
    cleaned_csv = preprocess_real_dataset(raw_csv)
    
    # Resolve absolute models directory path
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "..", "backend", "models")
    
    print("\nStarting training on real dataset...")
    metrics = train_model(cleaned_csv, model_dir=model_dir)
    print("\nTraining complete! Metrics summary:")
    for crop, crop_metrics in metrics.items():
        print(f"\nCrop: {crop.upper()}")
        print(f"  Random Forest - Val MAE: {crop_metrics['rf_mae']:.3f} t/ha, RMSE: {crop_metrics['rf_rmse']:.3f}")
        if crop_metrics.get('xgb_mae') is not None:
            print(f"  XGBoost       - Val MAE: {crop_metrics['xgb_mae']:.3f} t/ha, RMSE: {crop_metrics['xgb_rmse']:.3f}")
        else:
            print("  XGBoost       - (Not trained / unavailable)")
        
    # Clean up generated csv file
    if os.path.exists(cleaned_csv):
        os.remove(cleaned_csv)
        print("\nCleaned up preprocessed data file.")
