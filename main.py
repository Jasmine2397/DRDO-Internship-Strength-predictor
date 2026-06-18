from sklearn.model_selection import (
    train_test_split,
    KFold,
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


# =====================================================
# TRAIN + EVALUATE
# =====================================================

def train_and_evaluate(
        X,
        y,
        target_name
):

    feature_columns = list(X.columns)

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    models = get_models()

    best_score = -999
    best_model = None

    all_model_scores = {}

    print(f"\n===== Predicting {target_name} =====")

    cv = KFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    for name, model in models.items():

        try:

            scores = cross_val_score(

                model,
                X_scaled,
                y,

                cv=cv,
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

    X_train, X_test, y_train, y_test = train_test_split(

        X_scaled,
        y,

        test_size=0.2,
        random_state=42

    )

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

    try:

        analyze_feature_importance(

            best_model,
            X_test,
            y_test,
            feature_columns,
            target_name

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

    joblib.dump(
       parameter_ranges,
       "models/parameter_ranges.pkl"
    )
    
    dataset_info = {

        "total_samples": int(len(df)),
        "training_samples": int(len(df) * 0.8),
        "test_samples": int(len(df) * 0.2),
        "input_features": 6,
        "output_targets": 2

    }

    joblib.dump(
        dataset_info,
        "models/dataset_info.pkl"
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

    'Length_D_squared',
    'Length_BD2',
    'Length_over_D',
    'Length_over_B'
    ]

    print(
        "\n===== TRAINING STRENGTH MODEL ====="
    )

    X_strength = df[features]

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