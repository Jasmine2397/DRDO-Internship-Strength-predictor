import shap
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os


os.makedirs('outputs/plots', exist_ok=True)


def shap_analysis(model, X_train):

    # Convert to DataFrame if numpy array
    if isinstance(X_train, np.ndarray):
        X_train = pd.DataFrame(X_train)

    try:

        # For tree-based models
        if 'Forest' in str(type(model)) \
                or 'XGB' in str(type(model)) \
                or 'Boost' in str(type(model)) \
                or 'Tree' in str(type(model)):

            explainer = shap.TreeExplainer(model)

        else:
            # Generic explainer for linear/SVR models
            explainer = shap.Explainer(
                model.predict,
                X_train
            )

        shap_values = explainer(X_train)

        # Summary Plot
        shap.summary_plot(
            shap_values,
            X_train,
            show=False
        )

        plt.savefig(
            'outputs/plots/shap_summary.png',
            bbox_inches='tight'
        )

        plt.close()

        print("SHAP analysis completed successfully.")

    except Exception as e:

        print(f"SHAP analysis failed: {e}")