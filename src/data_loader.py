import pandas as pd


# =====================================================
# LOAD + CLEAN DATA
# =====================================================

def load_data():

    # =================================================
    # LOAD EXCEL
    # =================================================

    path = "data/raw/data'.xlsx"

    df = pd.read_excel(path)

    # =================================================
    # REMOVE EXTRA SPACES FROM COLUMN NAMES
    # =================================================

    df.columns = df.columns.str.strip()

    # =================================================
    # PRINT BASIC INFO
    # =================================================

    print("\n===== RAW DATA =====")
    print(df.head())

    print("\n===== DATA INFO =====")
    print(df.info())

    # =================================================
    # REMOVE UNUSED COLUMNS
    # =================================================

    df = df.drop(
        columns=[
            'S.No'
        ],
        errors='ignore'
    )

    # =================================================
    # HANDLE BEND TYPE
    # =================================================

    # Convert categorical bend type into numbers

    if 'Bend Type' in df.columns:

        df['Bend Type'] = (
            df['Bend Type']
            .astype(str)
            .str.strip()
            .str.lower()
        )

        bend_mapping = {

            '3-point': 0,
            '3 point': 0,
            'three point': 0,

            '4-point': 1,
            '4 point': 1,
            'four point': 1

        }

        df['Bend Type'] = (
            df['Bend Type']
            .map(bend_mapping)
        )

        # Fill unknown values safely
        df['Bend Type'] = (
            df['Bend Type']
            .fillna(0)
        )

    # =================================================
    # CONVERT NUMERIC COLUMNS
    # =================================================

    numeric_columns = [

    'Temperature (Celsius)',
    'Time (minutes)',
    'B(mm)',
    'D(mm)',
    'Span Length, mm',
    'Composite Density, g/cc',
    'Ramp rate, mm/min',
    'Strength, Mpa'
   ]

    for col in numeric_columns:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors='coerce'
            )

    # =================================================
    # REMOVE MISSING VALUES
    # =================================================

    df = df.drop_duplicates()
    df = df.dropna()

    # =================================================
    # RESET INDEX
    # =================================================

    df = df.reset_index(drop=True)

    # =================================================
    # FINAL CHECK
    # =================================================

    print("\n===== CLEANED DATA =====")
    print(df.head())

    print("\n===== FINAL SHAPE =====")
    print(df.shape)

    return df