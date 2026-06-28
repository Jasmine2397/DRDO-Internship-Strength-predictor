import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.inspection import (
    permutation_importance,
    PartialDependenceDisplay
)

import shap
import os

os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/metrics", exist_ok=True)


def analyze_feature_importance(
        model,
        X_test,
        y_test,
        feature_names,
        target_name
):

    print(f"\n===== Feature Analysis for {target_name} =====")

    
    if hasattr(model, "feature_importances_"):

        importance = model.feature_importances_

    elif hasattr(model, "coef_"):

        importance = np.abs(model.coef_)

    else:

        importance = np.zeros(len(feature_names))

    importance_df = pd.DataFrame({

        "Feature": feature_names,
        "Importance": importance

    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nFeature Importance:\n")
    print(importance_df)

    importance_df.to_csv(
        f"outputs/metrics/{target_name}_feature_importance.csv",
        index=False
    )

    

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature"
    )

    plt.title(
        f"Feature Importance - {target_name}"
    )

    plt.tight_layout()

    plt.savefig(
        f"outputs/plots/{target_name}_feature_importance.png"
    )

    plt.close()

    

    try:

        perm_result = permutation_importance(

            model,
            X_test,
            y_test,

            n_repeats=10,
            random_state=42,
            scoring="r2"

        )

        perm_df = pd.DataFrame({

            "Feature": feature_names,
            "Permutation Importance":
                perm_result.importances_mean

        })

        perm_df = perm_df.sort_values(

            by="Permutation Importance",
            ascending=False

        )

        perm_df.to_csv(

            f"outputs/metrics/"
            f"{target_name}_permutation_importance.csv",

            index=False

        )

        plt.figure(figsize=(10, 6))

        sns.barplot(

            data=perm_df,
            x="Permutation Importance",
            y="Feature"

        )

        plt.title(
            f"Permutation Importance - {target_name}"
        )

        plt.tight_layout()

        plt.savefig(

            f"outputs/plots/"
            f"{target_name}_permutation_importance.png"

        )

        plt.close()

    except Exception as e:

        print(
            f"Permutation importance failed: {e}"
        )

    

    try:

        X_df = pd.DataFrame(
            X_test,
            columns=feature_names
        )

        sample_size = min(2000, len(X_df))

        X_sample = X_df.sample(
            sample_size,
            random_state=42
        )

        explainer = shap.TreeExplainer(model)

        shap_values = explainer.shap_values(X_sample)

        plt.figure()

        shap.summary_plot(

            shap_values,
            X_sample,

            show=False

        )

        plt.tight_layout()

        plt.savefig(

            f"outputs/plots/"
            f"{target_name}_SHAP_summary.png",

            bbox_inches="tight"

        )

        plt.close()

    except Exception as e:

        print(
            f"SHAP analysis failed: {e}"
        )

    

    try:

        X_pdp = pd.DataFrame(
            X_test,
            columns=feature_names
        ).copy()

        X_pdp = X_pdp.astype(float)

        for col in X_pdp.columns:

            X_pdp[col] = pd.to_numeric(
                X_pdp[col],
                errors="coerce"
            )

        X_pdp = X_pdp.dropna()

        top_features = (
            importance_df
            .head(8)["Feature"]
            .tolist()
        )

        for feature in top_features:

            if feature not in X_pdp.columns:
                continue

            fig, ax = plt.subplots(
                figsize=(6, 4)
            )

            PartialDependenceDisplay.from_estimator(

                model,
                X_pdp,

                [feature],

                ax=ax

            )

            plt.tight_layout()

            safe_name = (
                feature
                .replace("/", "_")
                .replace(" ", "_")
                .replace(",", "_")
            )

            plt.savefig(

                f"outputs/plots/"
                f"{target_name}_PDP_"
                f"{safe_name}.png"

            )

            plt.close()

    except Exception as e:

        print(
            f"PDP generation failed: {e}"
        )

    


    try:

        X_pdp = pd.DataFrame(
            X_test,
            columns=feature_names
        ).copy()

        X_pdp = X_pdp.astype(float)

        for col in X_pdp.columns:

            X_pdp[col] = pd.to_numeric(
                X_pdp[col],
                errors="coerce"
            )

        X_pdp = X_pdp.dropna()

        interaction_pairs = [

            (
                "Composite Density, g/cc",
                "Temperature (Celsius)"
            ),

            (
                "Composite Density, g/cc",
                "Time (minutes)"
            )

        ]

        if "Ramp rate, mm/min" in feature_names:

            interaction_pairs.append(

                (
                    "Composite Density, g/cc",
                    "Ramp rate, mm/min"
                )

            )

        for f1, f2 in interaction_pairs:

            if (
                f1 not in X_pdp.columns
                or
                f2 not in X_pdp.columns
            ):
                continue

            fig, ax = plt.subplots(
                figsize=(6, 5)
            )

            PartialDependenceDisplay.from_estimator(

                model,
                X_pdp,

                [(f1, f2)],

                ax=ax

            )

            plt.tight_layout()

            plt.savefig(

                f"outputs/plots/"
                f"{target_name}_Interaction_"
                f"{f1[:8]}_{f2[:8]}.png"

            )

            plt.close()

    except Exception as e:

        print(
            f"Interaction PDP failed: {e}"
        )