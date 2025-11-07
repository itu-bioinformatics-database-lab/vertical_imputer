# Logging
import logging
import os

# Model architectures
from src.dataset_class.metabolight_large_dataset import MetabolightLargeDataset
from src.imputer.vae_imputer_model_single_dataset import VAEImputerKFoldModel


class VAEImputerModelLargeDatasetManager:
    """
    Args:
        metabolite_data (MetaboliteDataset): Study csv file obtained from Metabolomics Workbench
        epochs (int): Number of times the data is optimized
        study_name (str): Name of the study file for naming
        mode (str): Tune or Train select one
        model_name (str): VAE model to select, options as Bio, Gomari
    """

    MODEL_PATH_NAME = "models"
    LOGS_PATH_NAME = os.path.join(MODEL_PATH_NAME, "logs")

    # TODO belki n_latent shape e gore uretilebilir
    def __init__(
        self,
        metabolite_large_data: MetabolightLargeDataset,
        epochs: int,
        batch_size: int,
        n_latent: int,
        mode: str,
        model_name: str,
        verbose: bool,
    ) -> None:
        self.metabolite_large_data = metabolite_large_data

        self.epochs = epochs
        self.batch_size = batch_size
        self.n_latent = n_latent
        self.mode = mode
        self.model_name = model_name
        self.verbose = verbose

    def create_vae_imputer_models(self):
        self.vae_imputer_model_list = []
        for metabolight_dataset in self.metabolite_large_data.metabolight_dataset_list:
            vae_imputer_model = VAEImputerModel(
                metabolite_data=metabolight_dataset,
                epochs=self.epochs,
                batch_size=self.batch_size,
                n_latent=self.n_latent,
                mode=self.mode,
                model_name=self.model_name,
                verbose=self.verbose,
            )
            self.vae_imputer_model_list.append(vae_imputer_model)

    def init(self):
        self.create_vae_imputer_models()

    def run(self):
        for vae_imputer_model in self.vae_imputer_model_list:
            vae_imputer_model.run()

    def run_cross_validation(self, k_folds=5):
        for vae_imputer_model in self.vae_imputer_model_list:
            vae_imputer_model.cross_validation(k_folds=k_folds)
