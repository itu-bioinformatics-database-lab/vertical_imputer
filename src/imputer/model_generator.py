import os

import torch

# Dataset/Datamanager Class
from src.dataset_class.dataset_manager import DatasetManager

# Utils
from src.utils.metrics import MSE, R2, RMSELoss
from src.utils.torch_utils import reset_weights

# Model architectures
from src.vae.gomari_vae_pytorch import GomariVAE
from src.vae.metabolite_beta_vae import MetaboliteBetaVAE
from src.vae.vae_model import VAE


class KFoldModelGenerator:
    """
    VAE (Variational Autoencoder) KFold Model Generator Trainer - Masked Loss Function

    Parameters:
        - data_manager (DatasetManager): Study dataset manager wrapper obtained from Metabolomics Workbench / Metabolights.
        - epochs (int): Number of times the data is optimized.
        - batch_size (int): Batch size for training.
        - n_latent (int): Number of latent dimensions in the VAE model.
        - model_name (str): VAE model to select, options are 'bio','bio-beta', 'bio-annealed-beta', and 'gomari'.
        - verbose (bool): If True, print verbose information during training.

    Attributes:
        - MODEL_PATH_NAME (str): Name of the directory for saving trained models.
        - TENSORBOARD_LOGS_PATH (str): Path for saving tensorboard logs related to the training process.
    """

    MODEL_PATH_NAME = os.path.join("src", "models")

    def __init__(
        self,
        data_manager: DatasetManager,
        epochs: int,
        batch_size: int,
        model_name: str,
        n_latent: int,
        verbose: bool,
        logger,
        lr: float = 1e-3,
        kld_weight: float = 1e-2,
        beta: int = 4,
        gamma: float = 1000,
        max_capacity: int = 25,
        capacity_max_iter: int = 1e5,
    ) -> None:
        self.data_manager = data_manager
        self.study_name = self.data_manager.study_name
        self.n_features = self.data_manager.n_features

        self.epochs = epochs
        self.batch_size = batch_size

        self.model_name = model_name
        self.n_latent = n_latent
        self.lr = lr
        self.kld_weight = kld_weight
        self.beta = beta
        self.gamma = gamma
        self.max_capacity = max_capacity
        self.capacity_max_iter = capacity_max_iter

        self.verbose = verbose
        self.logger = logger
        self.init()

        if self.verbose:
            self.logger.info(f"MODEL GENERATOR: PyTorch: {self.vae}")

    def init(self):
        self.vae, self.vae_optimizer = self._init_vae()

    def _init_vae(self):
        if self.model_name == "bio":
            vae = VAE(
                n_features=self.n_features,
                n_latent=self.n_latent,
                kld_weight=self.kld_weight,
            )
        elif self.model_name == "bio-beta":
            vae = MetaboliteBetaVAE(
                n_features=self.n_features,
                n_latent=self.n_latent,
                loss_type="B",
                kld_weight=self.kld_weight,
                beta=self.beta,
            )
        elif self.model_name == "bio-annealed-beta":
            vae = MetaboliteBetaVAE(
                n_features=self.n_features,
                n_latent=self.n_latent,
                loss_type="A",
                kld_weight=self.kld_weight,
                beta=self.beta,
                gamma=self.gamma,
                max_capacity=self.max_capacity,
                capacity_max_iter=self.capacity_max_iter,
            )
        elif self.model_name == "gomari":
            vae = GomariVAE(
                n_features=self.n_features, n_intermediate=200, n_latent=self.n_latent
            )

        # Reset parameters
        vae.apply(reset_weights)

        # Optimizers
        vae_optimizer = torch.optim.Adam(vae.parameters(), lr=self.lr)

        return vae, vae_optimizer

    ################################# TRAIN #################################

    def _train_one_epoch(
        self, fold, train_loader=None, dataset_id=None, vae=None, vae_optimizer=None
    ):
        """
        Train the VAE (Variational Autoencoder) model with one epoch.

        Parameters:
            - fold: The fold index for cross-validation.
            - train_loader: DataLoader for training data.
            - dataset_id: Identifier for the dataset.
            - vae: The VAE model.
            - vae_optimizer: The optimizer for the VAE model.

        Returns:
            - vae: The trained VAE model.
            - vae_optimizer: The optimizer for the trained VAE model.
            - epoch_loss: Average loss over the epoch.
        """
        if vae is None:
            vae, vae_optimizer = self._init_vae()

        # Record epoch loss as the average of the batch losses
        epoch_loss = 0

        # Set model to train mode
        vae.train()

        # Iterate over mini batches
        for (
            x_train_batch,
            y_train_batch,
            mask_batch,
            label_mask_batch,
        ) in train_loader:
            # Normalization
            x_train_batch = self.data_manager.normalize(
                fold=fold, dataset=x_train_batch, dataset_id=dataset_id
            )
            y_train_batch = self.data_manager.normalize(
                fold=fold, dataset=y_train_batch, dataset_id=dataset_id
            )

            # Apply missing masks
            x_train_batch, y_train_batch = self._apply_masks(
                x_train_batch, y_train_batch, mask_batch, label_mask_batch
            )

            # Forwad Pass
            recon_outputs, mu, logvar = vae(x_train_batch)
            # Apply original missing mask to recon_outputs
            if mask_batch is not None:
                recon_outputs = recon_outputs * mask_batch

            # Loss Calculation
            batch_loss = vae.loss_function(recon_outputs, y_train_batch, mu, logvar)

            # Backward Pass
            vae_optimizer.zero_grad()
            batch_loss.backward()

            # Parameter update
            vae_optimizer.step()

            # Update epoch loss
            epoch_loss += batch_loss.item()

        # One epoch of training complete, calculate average training epoch loss
        epoch_loss /= len(train_loader)

        return vae, vae_optimizer, epoch_loss

    ################################# TEST #################################
    def _calculate_performance_metrics(
        self,
        recon_outputs: torch.Tensor,
        y_test_batch: torch.Tensor,
        label_mask_batch: torch.Tensor,
        mask_batch: torch.Tensor,
    ) -> dict:
        metrics = {}

        # Performance metrics - General Reconstruction
        metrics["R2"] = R2(recon_outputs, y_test_batch).item()
        metrics["MSE"] = MSE(recon_outputs, y_test_batch).item()
        metrics["RMSE"] = RMSELoss(recon_outputs, y_test_batch).item()

        # Simulated missingness metrics
        sim_recon_outputs = recon_outputs[~label_mask_batch]
        sim_y_test_batch = y_test_batch[~label_mask_batch]
        metrics["Sim-R2"] = R2(sim_recon_outputs, sim_y_test_batch).item()
        metrics["Sim-MSE"] = MSE(sim_recon_outputs, sim_y_test_batch).item()
        metrics["Sim-RMSE"] = RMSELoss(sim_recon_outputs, sim_y_test_batch).item()

        return metrics

    def _update_metrics(self, performance_metrics: dict, batch_metrics: dict) -> dict:
        for key in performance_metrics:
            performance_metrics[key] += batch_metrics[key]

        return performance_metrics

    def _average_metrics(self, performance_metrics: dict, num_batches: int) -> dict:
        for key in performance_metrics:
            performance_metrics[key] /= num_batches

        return performance_metrics

    def _test_vae(self, fold, test_loader, vae, dataset_id=None):
        """
        Test the VAE (Variational Autoencoder) model.

        Parameters:
            - fold: The fold index for cross-validation.
            - test_loader: DataLoader for test data.
            - vae: The trained VAE model.
            - dataset_id: Identifier for the dataset.

        Returns:
            - test_loss: Average loss over the test dataset.
            - performance_metrics: Dictionary containing performance metrics.
        """
        test_loss = 0
        performance_metrics = {
            "R2": 0,
            "MSE": 0,
            "RMSE": 0,
            "Sim-R2": 0,
            "Sim-MSE": 0,
            "Sim-RMSE": 0,
        }
        num_batches = len(test_loader)

        with torch.no_grad():
            for x_test_batch, y_test_batch, mask_batch, label_mask_batch in test_loader:
                x_test_batch = self.data_manager.normalize_test(
                    fold=fold, dataset=x_test_batch, dataset_id=dataset_id
                )
                # TODO: acaba y orginal olsa ne olurdu?
                y_test_batch = self.data_manager.normalize_test(
                    fold=fold, dataset=y_test_batch, dataset_id=dataset_id
                )

                # Apply missing masks
                x_test_batch, y_test_batch = self._apply_masks(
                    x_test_batch, y_test_batch, mask_batch, label_mask_batch
                )

                # Forwad Pass
                recon_outputs, mu, logvar = vae(x_test_batch)
                if mask_batch is not None:
                    recon_outputs *= mask_batch

                # Loss Calculation
                test_batch_loss = vae.loss_function(
                    recon_outputs, y_test_batch, mu, logvar, mask_batch
                )  # Same as train loss for comparision
                test_loss += test_batch_loss.item()

                # Performance metrics calculation
                batch_metrics = self._calculate_performance_metrics(
                    recon_outputs, y_test_batch, label_mask_batch, mask_batch
                )
                # Update the performance metrics
                performance_metrics = self._update_metrics(
                    performance_metrics, batch_metrics
                )

            # Average the performance metrics over the batches
            test_loss /= num_batches
            performance_metrics = self._average_metrics(
                performance_metrics, num_batches
            )

        return test_loss, performance_metrics

    ################################# CROSS VALIDATION #################################

    def cross_validation(self, save_models: bool = False) -> None:
        """Perform cross-validation on the VAE model."""

        self.train_losses_map, self.test_map = self._cross_validation(
            save_models=save_models
        )

    def _cross_validation(self, save_models: bool = False):
        """K-fold Cross Validation model evaluation"""
        vae_map = {}
        vae_optimizer_map = {}

        train_losses_map = {fold: [] for fold in range(self.data_manager.k_folds)}
        test_map = {
            fold: {"loss": [], "r2": [], "sim-r2": [], "rmse": []}
            for fold in range(self.data_manager.k_folds)
        }
        avg_test_loss, avg_r2, avg_sim_r2, avg_rmse = 0.0, 0.0, 0.0, 0.0

        self.logger.info(
            "###################-STARTED CROSS VALIDATION-###################"
        )

        self.logger.info(f"###################-STARTED TRAINING-###################")

        for epoch in range(self.epochs):
            self.logger.info(f"------------------------------------------------------")
            for (
                fold,
                train_loader,
                _,
                dataset_id,
            ) in self.data_manager.enumarate_train_test_loaders(self.batch_size):

                vae = vae_map.get(fold, None)
                vae_optimizer = vae_optimizer_map.get(fold, None)

                vae, vae_optimizer, train_epoch_loss = self._train_one_epoch(
                    fold=fold,
                    train_loader=train_loader,
                    dataset_id=dataset_id,
                    vae=vae,
                    vae_optimizer=vae_optimizer,
                )

                vae_map[fold] = vae
                vae_optimizer_map[fold] = vae_optimizer

                # Record
                train_losses_map[fold].append(train_epoch_loss)

                if self.verbose:
                    self.logger.info(
                        f"TRAIN:\t Fold: {fold} | Epoch: {epoch:3d} | Loss: {train_epoch_loss:.5f}"
                    )

        self.logger.info(f"###################-FINISHED TRAINING-###################")

        if save_models:
            for fold, vae in vae_map.items():
                self.save_vae(vae=vae, add_str=f"_cv{fold}")

        self.logger.info(f"###################-STARTED TESTING-###################")

        for (
            fold,
            _,
            test_loader,
            dataset_id,
        ) in self.data_manager.enumarate_train_test_loaders(self.batch_size):

            vae = vae_map.get(fold, None)

            test_loss, performance_metrics = self._test_vae(
                fold=fold, test_loader=test_loader, vae=vae, dataset_id=dataset_id
            )

            r2 = performance_metrics["R2"]
            sim_r2 = performance_metrics["Sim-R2"]
            rmse = performance_metrics["RMSE"]

            # Record
            test_map[fold]["loss"].append(test_loss)
            test_map[fold]["r2"].append(r2)
            test_map[fold]["sim-r2"].append(sim_r2)
            test_map[fold]["rmse"].append(rmse)

            if self.verbose:
                self.logger.info(
                    f"TEST:\t Fold: {fold} | R2: {r2:.5f} | Sim-R2: {sim_r2:.5f} | RMSE: {rmse:.5f} | Loss: {test_loss:.5f}"
                )

        self.logger.info(f"###################-FINISHED TESTING-###################")

        # Calculate the averages across all folds
        for fold, metric_dict in test_map.items():
            avg_test_loss += sum(metric_dict["loss"])
            avg_r2 += sum(metric_dict["r2"])
            avg_sim_r2 += sum(metric_dict["sim-r2"])
            avg_rmse += sum(metric_dict["rmse"])

        avg_test_loss /= len(test_map) * len(metric_dict["loss"])
        avg_r2 /= len(test_map) * len(metric_dict["r2"])
        avg_sim_r2 /= len(test_map) * len(metric_dict["sim-r2"])
        avg_rmse /= len(test_map) * len(metric_dict["rmse"])

        if self.verbose:
            self.logger.info(
                f"CROSS VALIDATION: Average| R2: {avg_r2:.5f} | Sim-R2: {avg_sim_r2:.5f} | RMSE: {avg_rmse:.5f} | Loss: {avg_test_loss:.5f}"
            )

        self.logger.info(
            f"###################-FINISHED CROSS VALIDATION-###################"
        )

        return train_losses_map, test_map

    ################################# UTILTY #################################

    def _apply_masks(
        self,
        x_batch: torch.Tensor,
        y_batch: torch.Tensor,
        mask_batch: torch.Tensor,
        label_mask_batch: torch.Tensor,
    ):
        """Apply two different masks to x and y batches in training and testing."""
        # Apply original missing mask
        if mask_batch is not None:
            x_batch *= mask_batch
            y_batch *= mask_batch

        # Apply generated missing mask
        if label_mask_batch is not None:
            x_batch *= label_mask_batch

        return x_batch, y_batch

    def create_fname(self, study_name, epochs, add_str: str = "") -> str:
        if self.model_name.lower() == "bio":
            return f"{study_name}_MetaboliteVAE_E{epochs}_{add_str}.pt"
        elif self.model_name.lower() == "bio-beta":
            return f"{study_name}_MetaboliteBetaVAE_E{epochs}_{add_str}.pt"
        elif self.model_name.lower() == "bio-annealed-beta":
            return f"{study_name}_MetaboliteAnnealedBetaVAE_E{epochs}_{add_str}.pt"
        elif self.model_name.lower() == "gomari":
            return f"{study_name}_GomariVAE_E{epochs}_{add_str}.pt"

    ################################# SAVE #################################

    def save_vae(self, vae=None, mode: str = None, add_str: str = ""):
        """Save the PyTorch model into .pt file."""

        if vae is None:
            vae = self.vae

        if mode is None:
            mode = self.__class__.__name__

        if not os.path.exists(self.MODEL_PATH_NAME):
            os.mkdir(self.MODEL_PATH_NAME)

        fname = self.create_fname(self.data_manager.study_name, self.epochs, add_str)
        fpath = os.path.join(self.MODEL_PATH_NAME, fname)

        # BUG: Save vae, not self.vae
        torch.save(vae, fpath)

        if self.verbose:
            self.logger.info(f"Model {fname} was saved.")
