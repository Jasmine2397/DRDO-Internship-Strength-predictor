import pandas as pd
import numpy as np

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

import matplotlib.pyplot as plt

import joblib


def evaluate_models(models, X_test, y_test):

    results = []

    best_model = None
    best_score = -999

    for name, model in models.items():

        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)

        mae = mean_absolute_error(y_test, y_pred)

        mse = mean_squared_error(y_test, y_pred)

        rmse = np.sqrt(mse)

        results.append({
            'Model': name,
            'R2': r2,
            'MAE': mae,
            'RMSE': rmse
        })

        print(f'\\n{name}')
        print(f'R2 Score: {r2}')
        print(f'RMSE: {rmse}')

        if r2 > best_score:
            best_score = r2
            best_model = model

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        'outputs/metrics/model_metrics.csv',
        index=False
    )

    # Save best model
    joblib.dump(best_model, 'models/best_model.pkl')

    return best_model