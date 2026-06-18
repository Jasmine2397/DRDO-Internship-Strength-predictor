import pandas as pd
import joblib

# =====================================================
# LOAD MODEL
# =====================================================

strength_model = joblib.load(
    'models/Strength_model.pkl'
)

strength_scaler = joblib.load(
    'models/Strength_scaler.pkl'
)

strength_features = joblib.load(
    'models/Strength_features.pkl'
)

# =====================================================
# CREATE FEATURES
# =====================================================

def create_features(
        temperature,
        time,
        b,
        d,
        length,
        density
):

    return {

        'Temperature (Celsius)': temperature,

        'Time (minutes)': time,

        'B(mm)': b,

        'D(mm)': d,

        'Span Length, mm': length,

        'Composite Density, g/cc': density,

        'B_D_Product': b * d,

        'D_squared': d ** 2,

        'Temp_Time': temperature * time,

        'B_over_D': b / d if d != 0 else 0,

        'Inverse_BD2':
            1 / (b * (d ** 2))
            if (b != 0 and d != 0)
            else 0,

        'Density_Temp':
            density * temperature,

        'Density_Time':
            density * time,

        'Length_D_squared':
            length * (d ** 2),

        'Length_BD2':
            length * b * (d ** 2),

        'Length_over_D':
            length / d if d != 0 else 0,

        'Length_over_B':
            length / b if b != 0 else 0
    }

# =====================================================
# PREDICTION
# =====================================================

def predict_values(inputs):

    temperature = float(
        inputs["Temperature (Celsius)"]
    )

    time = float(
        inputs["Time (minutes)"]
    )

    b = float(
        inputs["B(mm)"]
    )

    d = float(
        inputs["D(mm)"]
    )

    length = float(
        inputs["Span Length, mm"]
    )

    density = float(
        inputs["Composite Density, g/cc"]
    )

    feature_dict = create_features(
        temperature,
        time,
        b,
        d,
        length,
        density
    )

    # =============================================
    # STRENGTH PREDICTION
    # =============================================

    strength_df = pd.DataFrame(
        [[feature_dict[col] for col in strength_features]],
        columns=strength_features
    )

    strength_scaled = (
        strength_scaler.transform(
            strength_df
        )
    )

    strength_prediction = (
        strength_model.predict(
            strength_scaled
        )[0]
    )

    # =============================================
    # CALCULATE P USING FORMULA
    # Strength = (3/2) * (P*L)/(B*D²)
    #
    # Therefore:
    # P = (2 * Strength * B * D²) / (3 * L)
    # =============================================

    predicted_p = (
        2 *
        strength_prediction *
        b *
        (d ** 2)
    ) / (
        3 *
        length
    )

    return {

        "Predicted_Strength":
            round(
                float(strength_prediction),
                3
            ),

        "Predicted_P(KN)":
            round(
                float(predicted_p),
                3
            )

    }

# =====================================================
# OPTIONAL TEST
# =====================================================

if __name__ == "__main__":

    result = predict_values({

        "Temperature (Celsius)": 800,

        "Time (minutes)": 60,

        "B(mm)": 20,

        "D(mm)": 15,

        "Span Length, mm": 100,

        "Composite Density, g/cc": 1.85

    })

    print(result)