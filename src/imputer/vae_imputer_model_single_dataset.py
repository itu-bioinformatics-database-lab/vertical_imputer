# Logging
import logging
import os
import random

import numpy as np
import optuna
import torch
from sklearn.model_selection import KFold

# Dataset class
from src.dataset_class.metabolight_dataset import MetabolightDataset

# Model architectures
from src.vae.gomari_vae_pytorch import GomariVAE
from src.vae.metabolite_beta_vae import MetaboliteBetaVAE
from src.vae.vae_model import VAE

# import ray
# from ray import tune
# from ray.air.config import RunConfig
# from ray.tune import CLIReporter
# from ray.tune.schedulers import ASHAScheduler

# # Ray Tune globals
# # Training parameters.
# EPOCHS = 50
# # For ASHA scheduler in Ray Tune.
# MAX_NUM_EPOCHS = 100
# GRACE_PERIOD = 1
# # For search run (Ray Tune settings).
# CPU = 1
# GPU = 1
# # Number of random search experiments to run.
# NUM_SAMPLES = 10


class VAEImputerKFoldModel:
    """
    VAE (Variational Autoencoder) Imputer Model for k-fold cross-validation.

    Parameters:
        - metabolite_data (MetaboliteDataset): Study CSV file obtained from Metabolomics Workbench / Metabolights.
        - epochs (int): Number of times the data is optimized.
        - batch_size (int): Batch size for training.
        - n_latent (int): Number of latent dimensions in the VAE model.
        - mode (str): 'tune' or 'train', select one.
        - model_name (str): VAE model to select, options are 'bio','bio-beta','gomari'.
        - verbose (bool): If True, print verbose information during training.

    Attributes:
        MODEL_PATH_NAME (str): Name of the directory for saving trained models.
        LOGS_PATH_NAME (str): Path for saving logs related to the training process.
    """

    MODEL_PATH_NAME = "models"
    LOGS_PATH_NAME = os.path.join(MODEL_PATH_NAME, "logs")

    def __init__(
        self,
        metabolite_data: MetabolightDataset,
        epochs: int,
        batch_size: int,
        n_latent: int,
        mode: str,
        model_name: str,
        verbose: bool,
    ) -> None:
        self.metabolite_data = metabolite_data
        self.study_name = self.metabolite_data.study_name

        self.n_features = self.metabolite_data.n_features

        self.epochs = epochs
        self.batch_size = batch_size
        self.n_latent = n_latent
        self.mode = mode
        self.model_name = model_name
        self.verbose = verbose

        if self.mode == "train":
            self.init()
        elif self.mode == "tune":
            self._init_tune_logs()

    ################################# TRAIN #################################

    def init(self):
        self.vae, self.vae_optimizer = self._init_vae()

    def _init_vae(self):
        if self.model_name == "bio":
            vae = VAE(n_features=self.n_features, n_latent=self.n_latent)
        elif self.model_name == "bio-beta":
            vae = MetaboliteBetaVAE(
                n_features=self.n_features,
                n_latent=self.n_latent,
                loss_type="B",
            )
        elif self.model_name == "bio-annealed-beta":
            vae = MetaboliteBetaVAE(
                n_features=self.n_features,
                n_latent=self.n_latent,
                loss_type="A",
            )
        elif self.model_name == "gomari":
            vae = GomariVAE(
                n_features=self.n_features, n_intermediate=200, n_latent=self.n_latent
            )

        if self.verbose:
            print(f"PyTorch: {vae}")

        # Optimizers
        # TODO: lr=1e-3
        vae_optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
        return vae, vae_optimizer

    def train(self):
        self.vae, self.vae_train_losses = self._train_vae()

    def _train_vae(self, train_loader=None):
        """
        Train the VAE (Variational Autoencoder) model.

        Parameters:
        - train_loader (DataLoader): DataLoader for training batches. If None, uses the DataLoader from the dataset.

        Returns:
        - vae (VAE): Trained VAE model.
        - train_losses (list): List of training losses for each epoch.
        """
        print(f"###################-STARTED TRAINING-###################")

        if train_loader is None:
            train_loader = self.metabolite_data.vae_dataloader

        train_losses = []
        vae, vae_optimizer = self._init_vae()

        # Set model to train mode
        vae.train()
        # Training loop
        for epoch in range(self.epochs):
            # Record epoch loss as the average of the batch losses
            train_epoch_loss = 0

            # Iterate over mini batches
            for x_train_batch, y_train_batch, mask_batch in train_loader:
                # Forwad Pass
                recon_outputs, mu, logvar = vae(x_train_batch)

                # Loss Calculation
                train_batch_loss = vae.loss_function(
                    recon_outputs, y_train_batch, mu, logvar, mask_batch
                )

                # Backward Pass
                vae_optimizer.zero_grad()
                train_batch_loss.backward()

                # Parameter update
                vae_optimizer.step()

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
        return vae, train_losses

    ################################# TEST #################################

    def _test_vae(self, test_loader, vae):
        """
        Test the VAE (Variational Autoencoder) model.

        Parameters:
        - test_loader (DataLoader): DataLoader for testing batches. If None, uses the DataLoader from the dataset.
        """
        print(f"###################-STARTED TESTING-###################")

        # Iterate over mini batches
        test_loss = 0
        with torch.no_grad():
            for x_test_batch, y_test_batch, mask_batch in test_loader:
                # Forwad Pass
                recon_outputs, mu, logvar = vae(x_test_batch)

                # Loss Calculation
                test_batch_loss = vae.loss_function(
                    recon_outputs, y_test_batch, mu, logvar, mask_batch
                )  # Same as train loss for comparision

                # Update epoch loss
                test_loss += test_batch_loss.item()
            else:
                # One epoch of training complete, calculate average training epoch loss
                test_loss /= len(test_loader)

                if self.verbose:
                    print(f"TEST: Loss: {test_loss:.5f}")

        print(f"###################-FINISHED TESTING-###################")
        return test_loss

    ################################# CROSS VALIDATION #################################

    def cross_validation(self, k_folds: int) -> None:
        """
        Perform cross-validation on the VAE model.

        Parameters:
            - k_folds (int): Number of folds for cross-validation. Must be greater than or equal to 2.
        """
        assert (
            k_folds >= 2
        ), "Number of folds (k_folds) must be greater than or equal to 2."

        if k_folds < self.metabolite_data.n_instances:
            self.train_losses_list, self.test_loss_list = self._cross_validation(
                k_folds=k_folds
            )
        else:
            print(
                f"Number of instances is: {self.metabolite_data.n_instances}. "
                "Please choose a value of k_folds less than this."
            )

    def _cross_validation(self, k_folds: int):
        train_losses_list = []
        test_loss_list = []

        # Define the K-fold Cross Validator
        kfold = KFold(n_splits=k_folds, shuffle=True)

        print("--------------------------------")
        # K-fold Cross Validation model evaluation
        for fold, (train_ids, test_ids) in enumerate(kfold.split(self.metabolite_data)):
            print(f"---------------- FOLD {fold} ----------------")

            # Sample elements randomly from a given list of ids, no replacement.
            train_subsampler = torch.utils.data.SubsetRandomSampler(train_ids)
            test_subsampler = torch.utils.data.SubsetRandomSampler(test_ids)

            # Define data loaders for training and testing data in this fold
            train_loader = torch.utils.data.DataLoader(
                self.metabolite_data,
                batch_size=self.batch_size,
                sampler=train_subsampler,
            )
            test_loader = torch.utils.data.DataLoader(
                self.metabolite_data,
                batch_size=self.batch_size,
                sampler=test_subsampler,
            )

            vae, vae_train_losses = self._train_vae(train_loader=train_loader)
            self.save_vae(add_str=f"_cv{fold}")
            test_loss_value = self._test_vae(test_loader=test_loader, vae=vae)

            train_losses_list.append(vae_train_losses)
            test_loss_list.append(test_loss_value)

        return train_losses_list, test_loss_list

    ################################# OPTUNA: TUNE #################################

    def _init_tune_logs(self):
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

    def _finish_tune_logs(self):
        """Save Optuna tuning logs into a log file."""
        # Close the logger to ensure all logs are flushed to the file
        self.logger.removeHandler(self.file_handler)
        self.file_handler.close()

    # Optuna tune objective function
    def objective(self, trial):
        # Hyperparameter space to search from
        params = {
            "optimizer_name": trial.suggest_categorical("optimizer", ["Adam", "SGD"]),
            "learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-3),
            "latent_dim": trial.suggest_int("latent_dim", 5, 50),
        }

        # Initialize
        self.vae = VAE(n_features=self.n_features, n_latent=params["latent_dim"])
        self.vae_optimizer = getattr(torch.optim, params["optimizer_name"])(
            self.vae.parameters(), lr=params["learning_rate"]
        )

        # Train
        self.train()

        model_loss = self.vae_train_losses[-1]  # Last loss in the list, is final loss

        # Save every model with its trial.number
        self.save_vae(mode="tune", trial_number=trial.number, verbose=self.verbose)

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
            study_name=f"{self.study_name}-MetaboliteVAE-Hyperparameter-Tuning",
        )
        study.optimize(self.objective, n_trials=n_trials)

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

    def create_fname(self, study_name, epochs, add_str):
        if self.model_name.lower() == "bio":
            return f"{study_name}_MetaboliteVAE_E{epochs}_{add_str}.pt"
        elif self.model_name.lower() == "bio-beta":
            return f"{study_name}_MetaboliteBetaVAE_E{epochs}_{add_str}.pt"
        elif self.model_name.lower() == "bio-annealed-beta":
            return f"{study_name}_MetaboliteAnnealedBetaVAE_E{epochs}_{add_str}.pt"
        elif self.model_name.lower() == "gomari":
            return f"{study_name}_GomariVAE_E{epochs}_{add_str}.pt"

    @staticmethod
    def create_tune_model_fname(study_name, trial_number):
        return f"{study_name}_vae_imputer_trial_{trial_number}.pt"

    @staticmethod
    def create_logfname(study_name):
        return f"{study_name}_vae_imputer_tune_results.log"

    ################################# SAVE #################################

    def save_vae(
        self,
        vae=None,
        mode: str = None,
        trial_number: int = None,
        add_str: str = "",
    ):
        """Save the PyTorch model into .pt file."""

        if vae is None:
            vae = self.vae

        if mode is None:
            mode = self.mode

        if not os.path.exists(self.MODEL_PATH_NAME):
            os.mkdir(self.MODEL_PATH_NAME)

        if mode == "train":
            fname = self.create_fname(self.study_name, self.epochs, add_str)
            fpath = os.path.join(self.MODEL_PATH_NAME, fname)

        elif mode == "tune":
            # Store different trials in a single folder for each model, trial_0, trial_1 ...
            model_tune_fpath = os.path.join(
                self.MODEL_PATH_NAME, f"{self.study_name}_vae_imputer"
            )
            if not os.path.exists(model_tune_fpath):
                os.mkdir(model_tune_fpath)

            fname = self.create_tune_model_fname(self.study_name, trial_number)
            fpath = os.path.join(model_tune_fpath, fname)

        torch.save(self.vae, fpath)

        if self.verbose:
            print(f"Model {fname} was saved.")

    def run(self):
        self.train()
        self.save_vae()

    ################################# TUNE OPTION 2 #################################

    # def _tune_init(self):
    #     # Ray init for dashboard.log file
    #     ray.init(
    #         include_dashboard=False,
    #         _temp_dir="./outputs/dashboard_raytune_logs"
    #     )

    #     # Define the search space for the hyperparameters
    #     self.config = {
    #         "lr": tune.loguniform(1e-5, 1e-2)
    #     }

    #     # Schduler to stop bad performing trails.
    #     self.scheduler = ASHAScheduler(
    #         # metric="loss",
    #         # mode="min",
    #         max_t=MAX_NUM_EPOCHS,
    #         grace_period=GRACE_PERIOD,
    #         reduction_factor=2
    #     )

    # def _tune_vae(self):
    #     self._tune_init()

    #     # Implementation #2
    #     tuner = tune.Tuner(
    #         tune.with_resources(
    #             tune.with_parameters(self._tune_train_vae, n_features=self.n_features, data=self.data),
    #             resources={"cpu": CPU, "gpu": GPU}
    #         ),
    #         tune_config=tune.TuneConfig(
    #             metric="loss",
    #             mode="min",
    #             scheduler=self.scheduler,
    #             num_samples=NUM_SAMPLES, # random sample size = 10
    #         ),
    #         run_config=RunConfig(local_dir='./outputs/raytune_result'),
    #         param_space=self.config,
    #     )
    #     result = tuner.fit()

    #     # Extract the best trial run from the search.
    #     best_trial = result.get_best_trial(metric="loss", mode="min", scope="last")

    #     print(f"Best trial config: {best_trial.config}")
    #     print(f"Best trial final validation loss: {best_trial.last_result['loss']}")
