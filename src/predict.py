import pandas as pd
import joblib



strength_model = joblib.load(
    "models/Strength_model.pkl"
)

strength_features = joblib.load(
    "models/Strength_features.pkl"
)



def create_features(
    temperature,
    time,
    b,
    d,
    length,
    density,
    ramp_rate,
    bend_type
):

    return {

        'Temperature (Celsius)': temperature,
        'Time (minutes)': time,
        'B(mm)': b,
        'D(mm)': d,
        'Span Length, mm': length,
        'Composite Density, g/cc': density,
        'Ramp rate, mm/min': ramp_rate,
        'Bend Type': bend_type,

        'B_D_Product': b * d,

        'D_squared': d ** 2,

        'Temp_Time': temperature * time,

        'B_over_D':
            b / d if d != 0 else 0,

        'Inverse_BD2':
            1 / (b * (d ** 2))
            if (b != 0 and d != 0)
            else 0,

        'Density_Temp':
            density * temperature,

        'Density_Time':
            density * time,

        'Density_Temp_Time':
            density * temperature * time,

        'Ramp_Temp':
            ramp_rate * temperature,

        'Ramp_Time':
            ramp_rate * time,

        'Ramp_Temp_Time':
            ramp_rate * temperature * time,

        'Section_Modulus':
            b * (d ** 2),

        'Moment_Inertia':
            b * (d ** 3) / 12,

        'Slenderness':
            length / d if d != 0 else 0,

        'Length_D_squared':
            length * (d ** 2),

        'Length_BD2':
            length * b * (d ** 2),

        'Length_over_D':
            length / d if d != 0 else 0,

        'Length_over_B':
            length / b if b != 0 else 0
    }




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

    ramp_rate = float(
        inputs["Ramp rate, mm/min"]
    )

    bend_type = float(
        inputs["Bend Type"]
    )

    feature_dict = create_features(

        temperature,
        time,
        b,
        d,
        length,
        density,
        ramp_rate,
        bend_type

    )

    strength_df = pd.DataFrame(
        [feature_dict]
    )

    strength_df = strength_df[
        strength_features
    ]

    strength_prediction = (
        strength_model.predict(
            strength_df
        )[0]
    )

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




if __name__ == "__main__":

    result = predict_values({

        "Temperature (Celsius)": 1450,

        "Time (minutes)": 10,

        "B(mm)": 6,

        "D(mm)": 3,

        "Span Length, mm": 40,

        "Composite Density, g/cc": 2.20,

        "Ramp rate, mm/min": 0.5,

        "Bend Type": 3

    })

    print(result)