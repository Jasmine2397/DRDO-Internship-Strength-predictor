import shap
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

os.makedirs("outputs/plots", exist_ok=True)


def shap_analysis(
        model,
        X_train,
        feature_names=None
):

    try:

        

        if isinstance(X_train, np.ndarray):

            if feature_names is not None:

                X_train = pd.DataFrame(
                    X_train,
                    columns=feature_names
                )

            else:

                X_train = pd.DataFrame(X_train)

       

        X_train = X_train.copy()

        for col in X_train.columns:

            X_train[col] = pd.to_numeric(
                X_train[col],
                errors="coerce"
            )

        X_train = X_train.dropna()

       

        sample_size = min(
            2000,
            len(X_train)
        )

        X_sample = X_train.sample(
            sample_size,
            random_state=42
        )

        

        model_name = type(model).__name__

        if any(
            keyword in model_name
            for keyword in [
                "Forest",
                "XGB",
                "Boost",
                "Tree",
                "CatBoost"
            ]
        ):

            explainer = shap.TreeExplainer(
                model
            )

        else:

            explainer = shap.Explainer(
                model.predict,
                X_sample
            )

        
        shap_values = explainer(
            X_sample
        )

        

        plt.figure()

        shap.summary_plot(
            shap_values,
            X_sample,
            show=False
        )

        plt.tight_layout()

        plt.savefig(
            "outputs/plots/shap_summary.png",
            bbox_inches="tight",
            dpi=300
        )

        plt.close()

        
        plt.figure()

        shap.summary_plot(
            shap_values,
            X_sample,
            plot_type="bar",
            show=False
        )

        plt.tight_layout()

        plt.savefig(
            "outputs/plots/shap_bar.png",
            bbox_inches="tight",
            dpi=300
        )

        plt.close()

        print(
            "SHAP analysis completed successfully."
        )

    except Exception as e:

        print(
            f"SHAP analysis failed: {e}"
        )