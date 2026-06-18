import os
import re

import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs('outputs/plots', exist_ok=True)


def clean_filename(name):
    """
    Remove invalid filename characters.
    """
    return re.sub(r'[\\\\/*?:\"<>|]', "_", name)


def perform_eda(df):

    print(df.describe())

    # Correlation Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.savefig('outputs/plots/correlation_heatmap.png')
    plt.close()

    # Histograms
    df.hist(figsize=(15, 10))
    plt.tight_layout()
    plt.savefig('outputs/plots/histograms.png')
    plt.close()

    # Boxplots
    for column in df.select_dtypes(include='number').columns:

        safe_column = clean_filename(column)

        plt.figure(figsize=(6, 4))
        sns.boxplot(x=df[column])

        plt.title(f'Boxplot - {column}')

        plt.savefig(
            f'outputs/plots/boxplot_{safe_column}.png'
        )

        plt.close()

    # Pairplot
    pairplot = sns.pairplot(df)

    pairplot.savefig('outputs/plots/pairplot.png')

    plt.close()