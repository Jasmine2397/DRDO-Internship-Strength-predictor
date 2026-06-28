import pandas as pd




def load_data():



    path = "data/raw/data'.xlsx"

    df = pd.read_excel(path)



    df.columns = df.columns.str.strip()



    print("\n=RAW DATA=")
    print(df.head())

    print("\n=DATA INFO=")
    print(df.info())

    

    df = df.drop(
        columns=['S.No'],
        errors='ignore'
    )

    
    if 'Bend Type' in df.columns:

        df['Bend Type'] = pd.to_numeric(
            df['Bend Type'],
            errors='coerce'
        )

   

    numeric_columns = [

        'Temperature (Celsius)',
        'Time (minutes)',
        'B(mm)',
        'D(mm)',
        'Span Length, mm',
        'Composite Density, g/cc',
        'Ramp rate, mm/min',
        'Bend Type',
        'Strength, Mpa'

    ]

    for col in numeric_columns:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors='coerce'
            )

    

    df = df.drop_duplicates()
    df = df.dropna()

    

    if 'Bend Type' in df.columns:

        df['Bend Type'] = df['Bend Type'].astype(int)

    

    df = df.reset_index(drop=True)

    

    print("\n===== CLEANED DATA =====")
    print(df.head())

    print("\n===== FINAL SHAPE =====")
    print(df.shape)

    print("\n===== COLUMN DTYPES =====")
    print(df.dtypes)

    print("\n===== UNIQUE RAMP RATES =====")
    print(
        sorted(
            df['Ramp rate, mm/min'].unique()
        )
    )

    print("\n===== BEND TYPE VALUES =====")
    print(
        sorted(
            df['Bend Type'].unique()
        )
    )

    print("\n===== BEND TYPE DTYPE =====")
    print(
        df['Bend Type'].dtype
    )


    print("\n===== OPERATING REGIME DISTRIBUTION =====")

    regime_counts = (
        df.groupby(
            ["Ramp rate, mm/min", "Bend Type"]
        )
        .size()
        .reset_index(name="Samples")
    )

    print(regime_counts)

    return df