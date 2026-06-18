import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.inspection import (
    permutation_importance,
    PartialDependenceDisplay
)

import os

os.makedirs('outputs/plots', exist_ok=True)


def analyze_feature_importance(
        model,
        X_test,
        y_test,
        feature_names,
        target_name
):

    print(f"\n===== Feature Analysis for {target_name} =====")

    # ==========================================
    # FEATURE IMPORTANCE
    # ==========================================

    if hasattr(model, 'feature_importances_'):

        importance = model.feature_importances_

    elif hasattr(model, 'coef_'):

        importance = np.abs(model.coef_)

    else:

        result = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=10,
            random_state=42
        )

        importance = result.importances_mean

    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    })

    importance_df = importance_df.sort_values(
        by='Importance',
        ascending=False
    )

    print("\nFeature Importance:\n")
    print(importance_df)

    # Save CSV
    importance_df.to_csv(
        f'outputs/metrics/{target_name}_feature_importance.csv',
        index=False
    )

    # ==========================================
    # BAR PLOT
    # ==========================================

    plt.figure(figsize=(8, 5))

    sns.barplot(
        data=importance_df,
        x='Importance',
        y='Feature'
    )

    plt.title(
        f'Feature Importance - {target_name}'
    )

    plt.tight_layout()

    plt.savefig(
        f'outputs/plots/{target_name}_feature_importance.png'
    )

    plt.close()

    # ==========================================
    # PARTIAL DEPENDENCE PLOTS
    # ==========================================

    try:

        for i in range(len(feature_names)):

            fig, ax = plt.subplots(figsize=(6, 4))

            PartialDependenceDisplay.from_estimator(
                model,
                X_test,
                [i],
                feature_names=feature_names,
                ax=ax
            )

            plt.tight_layout()

            plt.savefig(
                f'outputs/plots/'
                f'{target_name}_PDP_'
                f'{feature_names[i]}.png'
            )

            plt.close()

    except Exception as e:

        print(f"PDP generation failed: {e}")