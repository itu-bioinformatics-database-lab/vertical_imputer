import logging
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import ray
import torch
from ray import tune
from ray.air.config import RunConfig
from ray.tune import CLIReporter
from ray.tune.schedulers import ASHAScheduler

from src.dataset_class.metabolight_dataset import MetabolightDataset

# VAE model
from src.vae.gomari_vae_pytorch import GomariVAE
from src.vae.vae_model import VAE

# # Ray Tune globals
# Training parameters.
EPOCHS = 50
# For ASHA scheduler in Ray Tune.
MAX_NUM_EPOCHS = 100
GRACE_PERIOD = 1
# For search run (Ray Tune settings).
CPU = 1
GPU = 1
# Number of random search experiments to run.
NUM_SAMPLES = 10


class VAEImputerModel:
    MODEL_PATH_NAME = "models"
    LOGS_PATH_NAME = os.path.join(MODEL_PATH_NAME, "logs")

    def __init__(
        self,
        metabolite_data: MetabolightDataset,
        epochs: int,
        mode: str,
        model_name: str,
        verbose: bool = True,
    ) -> None:
        """
        Initialize the VAEImputerModel.

        Parameters:
        - metabolite_data (MetabolightDataset): Dataset obtained from Metabolomics Workbench or Metabolights.
        - epochs (int): Number of times the data is optimized during training.
        - mode (str): 'tune' or 'train', select one.
        - model_name (str): VAE model to select, options are 'bio' or 'gomari'.
        - verbose (bool): If True, print verbose information to console.
        """
        self.metabolite_data = metabolite_data
        self.n_features = self.metabolite_data.n_features
        self.epochs = epochs
        self.study_name = self.metabolite_data.study_name
        self.mode = mode
        self.model_name = model_name
        self.verbose = verbose

        self.vae_train_losses = []

        if mode == "train":
            self.init()
        elif mode == "tune":
            self._init_tune_logs()

    ################################# TRAIN #################################

    def init(self):
        # Models
        if self.model_name == "bio":
            self.vae = VAE(n_features=self.n_features, n_latent=8)
        elif self.model_name == "gomari":
            # PAPER:
            # self.vae = GomariVAE(n_features=217, n_intermediate=200, n_latent=18)
            self.vae = GomariVAE(
                n_features=self.n_features, n_intermediate=200, n_latent=18
            )

        if self.verbose:
            print(f"PyTorch: {self.vae}")

        # Optimizers
        # TODO: lr=1e-3
        self.vae_optimizer = torch.optim.Adam(self.vae.parameters(), lr=1e-3)

    def train(self):
        if not self.metabolite_data.train_test_split:
            train_loader = self.metabolite_data.vae_dataloader
        else:
            train_loader = self.metabolite_data.vae_train_dataloader

        self.vae, self.vae_train_losses = self._train_vae(train_loader=train_loader)

    def _train_vae(self, train_loader=None):
        """
        Train the VAE (Variational Autoencoder) model.

        Parameters:
        - train_loader (DataLoader): DataLoader for training batches. If None, uses the DataLoader from the dataset.

        Returns:
        - vae (VAE): Trained VAE model.
        - train_losses (list): List of training losses for each epoch.
        """
        if train_loader is None:
            train_loader = self.metabolite_data.vae_dataloader

        print(f"###################-STARTED TRAINING-###################")
        train_losses = []

        # Set model to train mode
        self.vae.train()
        # Training loop
        for epoch in range(self.epochs):
            # Record epoch loss as the average of the batch losses
            train_epoch_loss = 0

            # Iterate over mini batches
            for x_train_batch, y_train_batch in train_loader:
                # Forwad Pass
                recon_outputs, mu, logvar = self.vae(x_train_batch)

                # Loss Calculation
                train_batch_loss = self.vae.loss_function(
                    recon_outputs, y_train_batch, mu, logvar
                )

                # Backward Pass
                self.vae_optimizer.zero_grad()
                train_batch_loss.backward()

                # Parameter update
                self.vae_optimizer.step()

                # Update epoch loss
                train_epoch_loss += train_batch_loss.item()
            else:
                # One epoch of training complete, calculate average training epoch loss
                train_epoch_loss /= len(train_loader)

                # Append epoch loss to main lists
                train_losses.append(train_epoch_loss)

                if self.verbose:
                    print(f"TRAIN:\tEpoch: {epoch:3d} | Loss: {train_epoch_loss:.5f}")

        print(f"###################-FINISHED TRAINING-###################")

        return self.vae, train_losses

    ################################# TEST #################################

    def test(self):
        self.vae_test_losses = self._test_vae(
            test_loader=self.metabolite_data.vae_test_dataloader
        )

    def _test_vae(self, test_loader=None) -> None:
        """
        Test the VAE (Variational Autoencoder) model.

        Parameters:
        - test_loader (DataLoader): DataLoader for testing batches. If None, uses the DataLoader from the dataset.
        """
        if test_loader is None:
            test_loader = self.metabolite_data.vae_test_dataloader

        with torch.no_grad():
            self.vae.eval()

            for x_test_batch, y_test_batch in test_loader:
                # Forwad Pass
                recon_outputs, mu, logvar = self.vae(x_test_batch)

                # Loss Calculation
                test_loss = self.vae.loss_function(
                    recon_outputs, y_test_batch, mu, logvar
                )

                if self.verbose:
                    print(f"TEST:\tLoss: {test_loss:.5f}")

    ################################# OPTUNA: TUNE #################################

    def _init_tune_logs(self) -> None:
        """Save Optuna tuning logs into a log file."""
        if not os.path.exists(self.LOGS_PATH_NAME):
            os.mkdir(self.LOGS_PATH_NAME)

        # Logging
        logfname = self.create_logfname(self.study_name)
        logfpath = os.path.join(self.LOGS_PATH_NAME, logfname)

        # Create a logger and configure it to log to a file
        self.logger = optuna.logging.get_logger("optuna")
        self.file_handler = logging.FileHandler(logfpath)
        self.logger.addHandler(self.file_handler)

    def _finish_tune_logs(self) -> None:
        """Save Optuna tuning logs into a log file."""
        # Close the logger to ensure all logs are flushed to the file
        self.logger.removeHandler(self.file_handler)
        self.file_handler.close()

    def objective(self, trial):
        if self.model_name == "bio":
            params = {
                "optimizer_name": trial.suggest_categorical(
                    "optimizer", ["Adam", "RMSprop"]
                ),
                "learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-3),
                "latent_dim": trial.suggest_int(
                    "latent_dim", int(self.n_features / 16), int(self.n_features / 8)
                ),
            }

            self.vae = VAE(n_features=self.n_features, n_latent=params["latent_dim"])
            self.vae_optimizer = getattr(torch.optim, params["optimizer_name"])(
                self.vae.parameters(), lr=params["learning_rate"]
            )

        elif self.model_name == "gomari":
            params = {
                "optimizer_name": trial.suggest_categorical(
                    "optimizer", ["Adam", "RMSprop", "SGD"]
                ),
                "learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-3),
                "indermediate_layer": trial.suggest_int(
                    "indermediate_layer", int(self.n_features / 2), self.n_features
                ),
                "latent_dim": trial.suggest_int(
                    "latent_dim", int(self.n_features / 4), int(self.n_features / 2)
                ),
            }

            self.vae = GomariVAE(
                n_features=self.n_features,
                n_intermediate=params["indermediate_layer"],
                n_latent=params["latent_dim"],
            )
            self.vae_optimizer = getattr(torch.optim, params["optimizer_name"])(
                self.vae.parameters(), lr=params["learning_rate"]
            )

        # Train
        self.train()

        model_loss = self.vae_train_losses[-1]  # Last loss in the list, is final loss

        # Save every model with its trial.number
        self.save_vae(mode="tune", trial_number=trial.number)

        return model_loss

    def tune_vae(self, n_trials: int = 5) -> None:
        """
        Hyperparameter tuning with Optuna

        Parameters:
        - n_trials (int): Number of optimization trials.

        """
        assert self.mode == "tune", "The mode must be set to 'tune' for this operation."

        # Create a study object and optimize the objective function.
        study = optuna.create_study(
            direction="minimize",
            study_name=self.get_optuna_study_name(),
        )
        study.optimize(self.objective, n_jobs=1, n_trials=n_trials)

        best_trial = study.best_trial

        if self.verbose:
            print(f"Number of finished trials: {len(study.trials)}")
            print("Best trial:")
            print(f"  Value: {best_trial.value}")
            print("  Params: ")
            for key, value in best_trial.params.items():
                print(f"    {key}: {value}")

        # Finish recording
        self._finish_tune_logs()

    ################################# UTILTY #################################

    def create_fname(self, study_name: str, epochs: int) -> str:
        if self.model_name == "bio":
            return f"{study_name}_MetaboliteVAE_E{epochs}.pt"
        elif self.model_name == "gomari":
            return f"{study_name}_GomariVAE_E{epochs}.pt"

    def create_plotfname(self) -> str:
        if self.model_name == "bio":
            return f"{self.study_name}_MetaboliteVAE_x{self.metabolite_data.vae_multiplier}_min_{self.metabolite_data.min_missing_th}_max_{self.metabolite_data.max_missing_th}_train_losses.png"
        elif self.model_name == "gomari":
            return f"{self.study_name}_GomariVAE_x{self.metabolite_data.vae_multiplier}_min_{self.metabolite_data.min_missing_th}_max_{self.metabolite_data.max_missing_th}_train_losses.png"

    def get_optuna_study_name(self) -> str:
        if self.model_name == "bio":
            return f"{self.study_name}-MetaboliteVAE-Hyperparameter-Tuning"
        elif self.model_name == "gomari":
            return f"{self.study_name}-GomariVAE-Hyperparameter-Tuning"

    def create_tune_model_fname(self, study_name: str, trial_number) -> str:
        if self.model_name == "bio":
            return f"{study_name}_MetaboliteVAE_trial_{trial_number}.pt"
        elif self.model_name == "gomari":
            return f"{study_name}_GomariVAE_trial_{trial_number}.pt"

    def create_logfname(self, study_name) -> str:
        if self.model_name == "bio":
            return f"{study_name}_MetaboliteVAE_tune_results.log"
        elif self.model_name == "gomari":
            return f"{study_name}_GomariVAE_tune_results.log"

    def plot_train_loss(
        self, mode: str = None, save_folder: str = os.path.join("src", "plots")
    ) -> None:
        """
        Plot training losses recorded over epochs.

        Parameters:
        - mode (str): Options: 'save' to save the plot, 'show' to display it.
        - save_folder (str): Folder to save the plot.
        """
        if not self.vae_train_losses:
            print("No training losses recorded.")
            return

        fig, axs = plt.subplots(figsize=(10, 6))
        axs.plot(self.vae_train_losses, label="Train Loss")
        axs.set_title(f"{self.study_name}-MetaboliteVAE")
        axs.set_xlabel("Epochs")
        axs.set_ylabel("Loss")
        axs.legend()

        if mode == "save":
            save_path = os.path.join(save_folder, self.create_plotfname())
            fig.savefig(save_path)
            print(f"Plot saved to path: {save_path}")
        elif mode == "show":
            plt.show()

    ################################# SAVE #################################

    def save_vae(self, mode: str, trial_number: int = None) -> None:
        """Save the PyTorch model into .pt file."""
        if not os.path.exists(self.MODEL_PATH_NAME):
            os.mkdir(self.MODEL_PATH_NAME)

        if mode == "train":
            fname = self.create_fname(self.study_name, self.epochs)
            fpath = os.path.join(self.MODEL_PATH_NAME, fname)

        elif mode == "tune":
            # Store different trials in a single folder for each model, trial_0, trial_1 ...
            model_tune_fpath = os.path.join(
                self.MODEL_PATH_NAME, f"{self.study_name}_MetaboliteVAE"
            )
            if not os.path.exists(model_tune_fpath):
                os.mkdir(model_tune_fpath)

            fname = self.create_tune_model_fname(self.study_name, trial_number)
            fpath = os.path.join(model_tune_fpath, fname)

        torch.save(self.vae, fpath)

        if self.verbose:
            print(f"Model {fname} was saved.")

    ################################# TUNE OPTION 2 #################################

    # def _tune_init(self):
    #     # Ray init for dashboard.log file
    #     ray.init(include_dashboard=False, _temp_dir="./outputs/dashboard_raytune_logs")

    #     # Define the search space for the hyperparameters
    #     self.config = {"lr": tune.loguniform(1e-5, 1e-2)}

    #     # Schduler to stop bad performing trails.
    #     self.scheduler = ASHAScheduler(
    #         # metric="loss",
    #         # mode="min",
    #         max_t=MAX_NUM_EPOCHS,
    #         grace_period=GRACE_PERIOD,
    #         reduction_factor=2,
    #     )

    # def _tune_vae(self) -> None:
    #     self._tune_init()

    #     # Implementation #2
    #     tuner = tune.Tuner(
    #         tune.with_resources(
    #             tune.with_parameters(
    #                 self._tune_train_vae, n_features=self.n_features, data=self.data
    #             ),
    #             resources={"cpu": CPU, "gpu": GPU},
    #         ),
    #         tune_config=tune.TuneConfig(
    #             metric="loss",
    #             mode="min",
    #             scheduler=self.scheduler,
    #             num_samples=NUM_SAMPLES,  # random sample size = 10
    #         ),
    #         run_config=RunConfig(local_dir="./outputs/raytune_result"),
    #         param_space=self.config,
    #     )
    #     result = tuner.fit()

    #     # Extract the best trial run from the search.
    #     best_trial = result.get_best_trial(metric="loss", mode="min", scope="last")

    #     print(f"Best trial config: {best_trial.config}")
    #     print(f"Best trial final validation loss: {best_trial.last_result['loss']}")
