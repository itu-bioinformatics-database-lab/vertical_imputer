import os

import pandas as pd

# Dataset/Datamanager Class
from src.dataset_class.metabolight_dataset import MetabolightDataset

# Basic Imputer scikit-learn style
from src.imputer.vae_imputer import VAEImputer


def save_reconstructed_csv(
    dataset: MetabolightDataset, vae_imputer: VAEImputer, output_path: str = None
) -> None:
    """
    Save the reconstructed DataFrame to a CSV file.

    Parameters:
    - dataset (MetabolightDataset): MetabolightDataset object containing the original data.
    - vae_imputer (VAEImputer): VAEImputer object for imputing missing values.
    - output_path (str): File path to save the reconstructed DataFrame as a CSV file.
    """
    RESULTS_PATH = os.path.join("src", "results")
    RECON_PATH = os.path.join(RESULTS_PATH, "reconstructions")
    model_name = vae_imputer.model_name.strip(".pt")

    if not os.path.exists(RESULTS_PATH):
        os.mkdir(RESULTS_PATH)

    if not os.path.exists(RECON_PATH):
        os.mkdir(RECON_PATH)

    # Simulate missing data for reconstruction
    missed_x = dataset._miss_some_data(fill_value=None, mode="full")

    reconstructed_data = vae_imputer.fit_transform(missed_x)

    recon_x_df = pd.DataFrame(
        reconstructed_data, columns=dataset._original_feature_names
    )
    output_path = os.path.join(
        RECON_PATH, f"{dataset.study_name}_{model_name}_recon.csv"
    )
    recon_x_df.to_csv(output_path, index=False)

    print(f"Reconstructed data saved to {output_path}")
