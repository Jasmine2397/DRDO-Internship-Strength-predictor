from sklearn.model_selection import (
    train_test_split,
    KFold,
    GroupKFold,
    GroupShuffleSplit,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

import numpy as np
import joblib
import os

from src.data_loader import load_data
from src.train import get_models
from src.feature_analysis import analyze_feature_importance
from src.residual_analysis import plot_residual_analysis

# =====================================================
# DATASET AUDIT
# =====================================================

def audit_dataset(df):

    print("\n===== DATASET AUDIT =====")

    feature_cols = [
        'Temperature (Celsius)',
        'Time (minutes)',
        'B(mm)',
        'D(mm)',
        'Span Length, mm',
        'Composite Density, g/cc',
        'Ramp rate, mm/min',
        'Bend Type'
    ]

    print(f"Total rows: {len(df)}")

    unique_configs = (
        df[feature_cols]
        .drop_duplicates()
        .shape[0]
    )

    print(
        f"Unique configurations: "
        f"{unique_configs}"
    )

    duplicate_rows = (
        df[feature_cols]
        .duplicated()
        .sum()
    )

    print(
        f"Duplicate feature rows: "
        f"{duplicate_rows}"
    )

    config_sizes = (
        df.groupby(feature_cols)
        .size()
    )

    print(
        "\nReplicates per configuration:"
    )

    print(
        config_sizes.describe()
    )

    strength_variation = (
        df.groupby(feature_cols)
        ['Strength, Mpa']
        .nunique()
    )

    multiple_strengths = (
        strength_variation > 1
    ).sum()

    print(
        f"\nConfigurations with "
        f"multiple strengths: "
        f"{multiple_strengths}"
    )

    print("\nStrength statistics:")

    print(
        df['Strength, Mpa']
        .describe()
    )

    print(
        "\nUnique strength values:"
    )

    print(
        df['Strength, Mpa']
        .nunique()
    )

    df["config_id"] = (
        df[feature_cols]
        .astype(str)
        .agg("_".join, axis=1)
    )

    return df
# =====================================================
# TRAIN + EVALUATE
# =====================================================

def train_and_evaluate(
        X,
        y,
        target_name
):

    feature_columns = list(X.drop(columns=["config_id"]).columns)

    groups = X["config_id"]

    # Save operating regime information
    regime_info = X[
        ["Ramp rate, mm/min", "Bend Type"]
    ].copy()

    X_model = X.drop(
        columns=["config_id"]
    )

    X_scaled = X_model.copy()
    scaler = None

    models = get_models()

    best_score = -999
    best_model = None

    all_model_scores = {}

    print(f"\n===== Predicting {target_name} =====")

    cv = GroupKFold(
        n_splits=5
    )


    

    for name, model in models.items():

        try:

            scores = cross_val_score(

                model,
                X_scaled,
                y,

                cv=cv,
                groups=groups,
                scoring='r2'

            )

            mean_score = scores.mean()

            all_model_scores[name] = round(
                mean_score * 100,
                2
            )

            print(
                f"{name}: "
                f"CV R² = {mean_score * 100:.2f}%"
            )


            if mean_score > best_score:

                best_score = mean_score
                best_model = model

        except Exception as e:

            print(
                f"{name}: Failed ({e})"
            )

    print(
        f"\nBest model for {target_name}: "
        f"{type(best_model).__name__}"
    )

    print(
        f"Cross Validation Accuracy: "
        f"{best_score * 100:.2f}%"
    )


    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        gss.split(X_scaled, y, groups)
    )

    X_train = X_scaled.iloc[train_idx]
    X_test = X_scaled.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Operating regime information for the holdout set
    regime_test = regime_info.iloc[test_idx].reset_index(drop=True)

    best_model.fit(
        X_train,
        y_train
    )

    preds = best_model.predict(
        X_test
    )

    r2 = r2_score(
        y_test,
        preds
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            preds
        )
    )

    mae = mean_absolute_error(
        y_test,
        preds
    )

    print(
        f"\nHoldout R² : {r2 * 100:.2f}%"
    )

    print(
        f"RMSE : {rmse:.4f}"
    )

    print(
        f"MAE : {mae:.4f}"
    )

    plot_residual_analysis(
        y_test,
        preds,
        target_name
    )

    print("\n===== PERFORMANCE BY OPERATING REGIME =====")

    results = regime_test.copy()
    results["Actual"] = y_test.reset_index(drop=True)
    results["Predicted"] = preds

    for (ramp, bend), group in results.groupby(
        ["Ramp rate, mm/min", "Bend Type"]
    ):

        r2 = r2_score(
            group["Actual"],
            group["Predicted"]
        )

        rmse = np.sqrt(
            mean_squared_error(
                group["Actual"],
                group["Predicted"]
            )
        )

        mae = mean_absolute_error(
            group["Actual"],
            group["Predicted"]
        )

        print(
            f"Ramp={ramp}, "
            f"Bend={bend} | "
            f"Samples={len(group)} | "
            f"R²={r2*100:.2f}% | "
            f"RMSE={rmse:.4f} | "
            f"MAE={mae:.4f}"
        )

    try:

        from src.explainability import shap_analysis

        analyze_feature_importance(

            best_model,
            X_test,
            y_test,
            feature_columns,
            target_name

        )

        shap_analysis(
            best_model,
            X_test,
            feature_columns
        )

    except Exception as e:

        print(
            f"Feature analysis failed: {e}"
        )

    best_model.fit(
        X_scaled,
        y
    )

    os.makedirs(
        "models",
        exist_ok=True
    )

    joblib.dump(

        best_model,
        f"models/{target_name}_model.pkl"

    )

    if scaler is not None:
        joblib.dump(
            scaler,
            f"models/{target_name}_scaler.pkl"
        )

    joblib.dump(

        feature_columns,
        f"models/{target_name}_features.pkl"

    )

    print(
        f"✓ Saved {target_name} model"
    )

    model_info = {

       "best_model": type(best_model).__name__,

       "cv_r2": round(best_score * 100, 2),

       "holdout_r2": round(r2 * 100, 2),

       "rmse": round(rmse, 4),

       "mae": round(mae, 4),

       "all_model_scores": all_model_scores,

   }

    joblib.dump(
       model_info,
       f"models/{target_name}_model_info.pkl"
   )

    return {

        'model': best_model,
        'score': best_score

    }


# =====================================================
# MAIN
# =====================================================

def main():

    print(
        "\n===== LOADING DATA ====="
    )

    df = load_data()
    df = audit_dataset(df)

    print(
        "\n===== FEATURE ENGINEERING ====="
    )

    df['B_D_Product'] = (
        df['B(mm)']
        *
        df['D(mm)']
    )

    df['D_squared'] = (
        df['D(mm)'] ** 2
    )

    df['Temp_Time'] = (
        df['Temperature (Celsius)']
        *
        df['Time (minutes)']
    )

    df['B_over_D'] = (
        df['B(mm)']
        /
        df['D(mm)']
    )

    df['Inverse_BD2'] = (
        1 /
        (
            df['B(mm)']
            *
            (
                df['D(mm)'] ** 2
            )
        )
    )

    df['Density_Temp'] = (
        df['Composite Density, g/cc']
        *
        df['Temperature (Celsius)']
    )

    df['Density_Time'] = (
        df['Composite Density, g/cc']
        *
        df['Time (minutes)']
    )

    df['Density_Temp_Time'] = (
        df['Composite Density, g/cc']
        *
        df['Temperature (Celsius)']
        *
        df['Time (minutes)']
    )

    df['Ramp_Temp'] = (
        df['Ramp rate, mm/min']
        *
        df['Temperature (Celsius)']
    )

    df['Ramp_Time'] = (
        df['Ramp rate, mm/min']
        *
        df['Time (minutes)']
    )

    df['Ramp_Temp_Time'] = (
        df['Ramp rate, mm/min']
        *
        df['Temperature (Celsius)']
        *
        df['Time (minutes)']
    )

    df['Section_Modulus'] = (
        df['B(mm)']
        *
        (df['D(mm)'] ** 2)
    )

    df['Moment_Inertia'] = (
        df['B(mm)']
        *
        (df['D(mm)'] ** 3)
        / 12
    )

    df['Slenderness'] = (
        df['Span Length, mm']
        /
        df['D(mm)']
    )

    df['Length_D_squared'] = (
        df['Span Length, mm']
        *
        (df['D(mm)'] ** 2)
    )

    df['Length_BD2'] = (
        df['Span Length, mm']
        *
        df['B(mm)']
        *
        (df['D(mm)'] ** 2)
    )

    df['Length_over_D'] = (
        df['Span Length, mm']
        /
        df['D(mm)']
   )

    df['Length_over_B'] = (
        df['Span Length, mm']
        /
        df['B(mm)']
  )

    print(
        "✓ Features created"
    )

    parameter_ranges = {

        "Temperature (Celsius)": {
            "min": float(df["Temperature (Celsius)"].min()),
            "max": float(df["Temperature (Celsius)"].max())
        },

        "Time (minutes)": {
            "min": float(df["Time (minutes)"].min()),
            "max": float(df["Time (minutes)"].max())
        },

        "B(mm)": {
           "min": float(df["B(mm)"].min()),
           "max": float(df["B(mm)"].max())
        },

        "D(mm)": {
           "min": float(df["D(mm)"].min()),
           "max": float(df["D(mm)"].max())
        },

        "Span Length, mm": {
           "min": float(df["Span Length, mm"].min()),
           "max": float(df["Span Length, mm"].max())
        },

        "Composite Density, g/cc": {
           "min": float(df["Composite Density, g/cc"].min()),
           "max": float(df["Composite Density, g/cc"].max())
       }

    }

    os.makedirs(
        "models",
        exist_ok=True
    )

    joblib.dump(
       parameter_ranges,
       "models/parameter_ranges.pkl"
    )

    features = [

    'Temperature (Celsius)',
    'Time (minutes)',
    'B(mm)',
    'D(mm)',
    'Span Length, mm',
    'Composite Density, g/cc',

    'B_D_Product',
    'D_squared',
    'Temp_Time',
    'B_over_D',

    'Inverse_BD2',
    'Density_Temp',
    'Density_Time',
    'Ramp rate, mm/min',
    'Bend Type',

    'Density_Temp_Time',

    'Ramp_Temp',
    'Ramp_Time',
    'Ramp_Temp_Time',

    'Section_Modulus',
    'Moment_Inertia',
    'Slenderness',

    'Length_D_squared',
    'Length_BD2',
    'Length_over_D',
    'Length_over_B'
    ]

    
    dataset_info = {

        "total_samples": int(len(df)),
        "training_samples": int(len(df) * 0.8),
        "test_samples": int(len(df) * 0.2),
        "input_features": len(features),
        "output_targets": 1

    }

    joblib.dump(
        dataset_info,
        "models/dataset_info.pkl"
    )
   

    
    print(
        "\n===== TRAINING STRENGTH MODEL ====="
    )

    features_with_group = (
        features +
        ["config_id"]
    )

    X_strength = df[
        features_with_group
    ]


    y_strength = df['Strength, Mpa']

    train_and_evaluate(

        X_strength,
        y_strength,
        "Strength"

    )

    

    print(
        "\n===== TRAINING COMPLETED ====="
    )


# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":

    main()