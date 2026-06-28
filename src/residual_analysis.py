import os

import matplotlib.pyplot as plt
import numpy as np


def plot_residual_analysis(
    y_true,
    y_pred,
    target_name
):
    """
    Generates regression diagnostic plots:
    1. Predicted vs Actual
    2. Residual vs Predicted
    3. Residual Histogram
    """

    os.makedirs("outputs", exist_ok=True)

    residuals = y_true - y_pred

    # ---------------------------------------------------
    # Predicted vs Actual
    # ---------------------------------------------------

    plt.figure(figsize=(6, 6))

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.7
    )

    min_val = min(
        y_true.min(),
        y_pred.min()
    )

    max_val = max(
        y_true.max(),
        y_pred.max()
    )

    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        'r--',
        linewidth=2
    )

    plt.xlabel("Actual Strength (MPa)")
    plt.ylabel("Predicted Strength (MPa)")
    plt.title("Predicted vs Actual")

    plt.tight_layout()

    plt.savefig(
        f"outputs/{target_name}_predicted_vs_actual.png",
        dpi=300
    )

    plt.close()

    # ---------------------------------------------------
    # Residual vs Predicted
    # ---------------------------------------------------

    plt.figure(figsize=(6, 5))

    plt.scatter(
        y_pred,
        residuals,
        alpha=0.7
    )

    plt.axhline(
        y=0,
        color="red",
        linestyle="--"
    )

    plt.xlabel("Predicted Strength (MPa)")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residual vs Predicted")

    plt.tight_layout()

    plt.savefig(
        f"outputs/{target_name}_residual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    # ---------------------------------------------------
    # Residual Histogram
    # ---------------------------------------------------

    plt.figure(figsize=(6, 5))

    plt.hist(
        residuals,
        bins=30
    )

    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution")

    plt.tight_layout()

    plt.savefig(
        f"outputs/{target_name}_residual_histogram.png",
        dpi=300
    )

    plt.close()

    print("\n✓ Residual analysis completed.")