import logging
import os

import optuna
import torch

from src.imputer.model_generator import KFoldModelGenerator

# Utils
from src.utils.torch_utils import reset_weights

# Model architectures
from src.vae.metabolite_beta_vae import MetaboliteBetaVAE
from src.vae.vae_model import VAE


class OptunaTuner:
    """
    Optuna Tuner class for model hyperparameter tuning
    """

    def __init__(
        self,
        model_generator: KFoldModelGenerator,
        verbose: bool = True,
    ) -> None:
        self.LOGS_PATH_NAME = os.path.join("src", "logs")

        self.model_generator = model_generator
        self.data_manager = self.model_generator.data_manager

        self.model_name = self.model_generator.model_name
        self.study_name = self.model_generator.study_name
        self.n_features = self.model_generator.n_features
        self.batch_size = self.model_generator.batch_size
        self.epochs = self.model_generator.epochs

        self.verbose = verbose

        self._init_tune_logs()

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
        """Close the logger to ensure all logs are flushed to the file"""
        self.logger.removeHandler(self.file_handler)
        self.file_handler.close()

    def objective(self, trial):
        if self.model_name == "bio":
            params = {
                "optimizer_name": trial.suggest_categorical("optimizer", ["Adam"]),
                "learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-3),
                "latent_dim": trial.suggest_int(
                    "latent_dim", int(self.n_features / 16), int(self.n_features / 8)
                ),
                "kld_weight": trial.suggest_float("kld_weight", 1e-6, 1.0),
            }

            self.vae = VAE(
                n_features=self.n_features,
                n_latent=params["latent_dim"],
                kld_weight=params["kld_weight"],
            )
            self.vae_optimizer = getattr(torch.optim, params["optimizer_name"])(
                self.vae.parameters(), lr=params["learning_rate"]
            )

        elif self.model_name == "bio-beta":
            params = {
                "optimizer_name": trial.suggest_categorical("optimizer", ["Adam"]),
                "learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-3),
                "latent_dim": trial.suggest_int(
                    "latent_dim", int(self.n_features / 16), int(self.n_features / 8)
                ),
                "kld_weight": trial.suggest_float("kld_weight", 1e-6, 1.0),
                "beta": trial.suggest_int("beta", 2, 20),
            }

            self.vae = MetaboliteBetaVAE(
                n_features=self.n_features,
                n_latent=params["latent_dim"],
                loss_type="B",
                kld_weight=params["kld_weight"],
                beta=params["beta"],
            )
            self.vae_optimizer = getattr(torch.optim, params["optimizer_name"])(
                self.vae.parameters(), lr=params["learning_rate"]
            )

        elif self.model_name == "bio-annealed-beta":
            params = {
                "optimizer_name": trial.suggest_categorical("optimizer", ["Adam"]),
                "learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-3),
                "latent_dim": trial.suggest_int(
                    "latent_dim", int(self.n_features / 16), int(self.n_features / 8)
                ),
                "kld_weight": trial.suggest_float("kld_weight", 1e-6, 1.0),
                "beta": trial.suggest_int("beta", 2, 20),
                "gamma": trial.suggest_float("gamma", 1.0, 10.0),
                "max_capacity": trial.suggest_int("max_capacity", 0, 25),
                "capacity_max_iter": trial.suggest_int("capacity_max_iter", 1e3, 1e5),
            }

            self.vae = MetaboliteBetaVAE(
                n_features=self.n_features,
                n_latent=params["latent_dim"],
                loss_type="A",
                kld_weight=params["kld_weight"],
                beta=params["beta"],
                gamma=params["gamma"],
                max_capacity=params["max_capacity"],
                capacity_max_iter=params["capacity_max_iter"],
            )
            self.vae_optimizer = getattr(torch.optim, params["optimizer_name"])(
                self.vae.parameters(), lr=params["learning_rate"]
            )

        # Reset parameters
        self.vae.apply(reset_weights)

        print(f"###################-STARTED TRAINING-###################")

        for epoch in range(self.epochs):
            # print(f"------------------------------------------------------")

            for (
                fold,
                train_loader,
                _,
                dataset_id,
            ) in self.data_manager.enumarate_train_test_loaders(self.batch_size):

                # Only train a single model in kfold
                if fold == 0:
                    (
                        self.vae,
                        self.vae_optimizer,
                        epoch_loss,
                    ) = self.model_generator._train_one_epoch(
                        fold=fold,
                        train_loader=train_loader,
                        dataset_id=dataset_id,
                        vae=self.vae,
                        vae_optimizer=self.vae_optimizer,
                    )

                    if self.verbose:
                        print(f"TRAIN:\t Epoch: {epoch:3d} | Loss: {epoch_loss:.5f}")

        print(f"###################-FINISHED TRAINING-###################")

        model_loss = epoch_loss

        return model_loss

    def tune(self, n_trials: int) -> None:
        """Hyperparameter tuning with Optuna."""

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

        self._finish_tune_logs()

    ################################# UTILTY #################################

    def get_optuna_study_name(self) -> str:
        if self.model_name == "bio":
            return f"{self.study_name}-MetaboliteVAE-Hyperparameter-Tuning"
        elif self.model_name == "bio-beta":
            return f"{self.study_name}-MetaboliteBetaVAE-Hyperparameter-Tuning"
        elif self.model_name == "bio-annealed-beta":
            return f"{self.study_name}-MetaboliteAnnealedBetaVAE-Hyperparameter-Tuning"
        elif self.model_name == "gomari":
            return f"{self.study_name}-GomariVAE-Hyperparameter-Tuning"

    def create_logfname(self, study_name) -> str:
        if self.model_name == "bio":
            return f"{study_name}_MetaboliteVAE_tune_results.log"
        elif self.model_name == "bio-beta":
            return f"{study_name}_MetaboliteBetaVAE_tune_results.log"
        elif self.model_name == "bio-annealed-beta":
            return f"{study_name}_MetaboliteAnnealedBetaVAE_tune_results.log"
        elif self.model_name == "gomari":
            return f"{study_name}_GomariVAE_tune_results.log"
