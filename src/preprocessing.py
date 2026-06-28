import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import TARGET_COLUMNS

import joblib


def remove_outliers_iqr(df):

    numeric_cols = df.select_dtypes(include=np.number).columns

    for col in numeric_cols:

        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)

        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        df = df[(df[col] >= lower) & (df[col] <= upper)]

    return df


def preprocess_data(df):

    # Drop unnecessary columns
    drop_cols = ['S.No']

    df = df.drop(columns=drop_cols, errors='ignore')

    # Remove constant columns
    constant_columns = [
        col for col in df.columns
        if df[col].nunique() == 1
    ]

    df = df.drop(columns=constant_columns)

    # Missing values
    df = df.dropna()

    # Duplicates
    df = df.drop_duplicates()

    # Outliers
    df = remove_outliers_iqr(df)

    # Targets
    y = df[TARGET_COLUMNS]

    # Features
    X = df.drop(columns=TARGET_COLUMNS)

    # Scaling
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # Save scaler
    joblib.dump(scaler, 'models/scaler.pkl')

    # Split
    X_train, X_test, y_train, y_test = from sklearn.model_selection import GroupShuffleSplit

        gss = GroupShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=42
        )

        train_idx, test_idx = next(
            gss.split(
                X_model,
                y,
                groups=groups
            )
        )

        X_train = X_model.iloc[train_idx]
        X_test = X_model.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]
    

    return X_train, X_test, y_train, y_test, scaler