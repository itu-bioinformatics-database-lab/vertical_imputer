import os

import numpy as np
import pandas as pd

# Dataset/Datamanager Class
from src.dataset_class.dataset_manager import DatasetManager
from src.dataset_class.metabolight_dataset import MetabolightDataset
from src.dataset_class.multiple_dataset_manager import MultipleDatasetManager

# KFold Model Generator Trainer
from src.imputer.model_generator import KFoldModelGenerator

# Basic Imputer scikit-learn style
from src.imputer.vae_imputer import VAEImputer

# Normal Trainer
from src.imputer.vae_imputer_model import VAEImputerModel

# KFold Trainer
from src.imputer.vae_imputer_model_single_dataset import VAEImputerKFoldModel

# Utils
from src.utils.constants import *
from src.utils.io_utils import *
from src.utils.metrics import *

if __name__ == "__main__":
    ########################################## DATA PATHS ##########################################

    # ST000987
    # fpath = os.path.join(WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH, "ST000987.csv")

    # ST000004_ST000915_ST000136_ST000916_ST002400_jaccard.csv
    # fpath = os.path.join(
    #     "datasets",
    #     "disease_datasets",
    #     "metabolomics_workbench",
    #     "04_00_jaccard_merge",
    #     "ST000004_ST000915_ST000136_ST000916_ST002400_jaccard.csv",
    # )

    # ST000042_ST000105_ST000106_ST000044_ST000041_jaccard.csv
    # fpath = os.path.join(
    #     "datasets",
    #     "disease_datasets",
    #     "metabolomics_workbench",
    #     "04_00_jaccard_merge",
    #     "ST000042_ST000105_ST000106_ST000044_ST000041_jaccard.csv",
    # )

    # ST000002_ST000061_jaccard.csv
    # fpath = os.path.join(
    #     "datasets",
    #     "disease_datasets",
    #     "metabolomics_workbench",
    #     "04_00_jaccard_merge",
    #     "ST000002_ST000061_jaccard.csv",
    # )

    ########################################## DATASET ##########################################

    # # Check min and max missing from the overal dataset missingness
    # metabolite_dataset = MetabolightDataset(
    #     file_path=fpath,
    #     fill_na_mode="random",
    #     train_test_split=False,
    #     simulate_missing=True,
    #     fill_value=0,
    #     min_missing_th=0.0,
    #     max_missing_th=0.0,
    #     batch_size=16,
    #     seed=1773,
    #     verbose=True,
    # )

    ################################ NORMAL TRAINER ################################

    # # Normal Trainer - No Masked Loss Function
    # normal_trainer = VAEImputerModel(
    #     metabolite_data=metabolite_dataset,
    #     epochs=100,
    #     mode="train",
    #     model_name="gomari",
    #     verbose=True,
    # )

    # # Tune
    # normal_trainer.tune_vae(n_trials=10)

    # # Train
    # normal_trainer.train()
    # normal_trainer.save_vae(mode="train")
    # normal_trainer.plot_train_loss(mode="show")
    # normal_trainer.test()

    ################################ KFOLD TRAINER ################################

    # # KFold Trainer - Masked Loss Function
    # kfold_trainer = VAEImputerKFoldModel(
    #     metabolite_data=metabolite_dataset,
    #     epochs=100,
    #     batch_size=16,
    #     n_latent=40,
    #     mode="train",
    #     model_name="bio",
    #     verbose=True,
    # )

    # # K-Fold Cross Validation
    # kfold_trainer.cross_validation(k_folds=10)

    ################## KFOLD MODEL GENERATOR TRAINER - SINGLE STUDY ##################

    # # KFold Model Generator Trainer - Masked Loss Function
    # data_manager = DatasetManager(metabolite_dataset, k_folds=5, seed=1773)
    # kfold_model_generator = KFoldModelGenerator(
    #     data_manager=data_manager,
    #     epochs=100,
    #     batch_size=16,
    #     n_latent=40,
    #     model_name="bio",
    #     verbose=True,
    # )

    # # K-Fold Cross Validation
    # kfold_model_generator.cross_validation()

    ################## KFOLD MODEL GENERATOR TRAINER - MULTIPLE STUDIES ##################

    # datamanager_list = []

    # for ds_fname in os.listdir(WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH):
    #     print(f"################ {ds_fname} is STARTING ... ##################")
    #     try:
    #         ds_path = os.path.join(
    #             WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH, ds_fname
    #         )
    #         metabolight_dataset = MetabolightDataset(
    #             file_path=ds_path,
    #             fill_na_mode="knn",
    #             train_test_split=False,
    #             simulate_missing=True,
    #             fill_value=0,
    #             min_missing_th=0.15,
    #             max_missing_th=0.20,
    #             batch_size=16,
    #             vae_multiplier=16,
    #             seed=1,
    #             verbose=True,
    #         )

    #         data_manager = DatasetManager(metabolight_dataset, k_folds=5, seed=1773)
    #         datamanager_list.append(data_manager)
    #     except:
    #         print(f"ERROR: {ds_fname}")

    # multiple_dm = MultipleDatasetManager(
    #     datamanager_list=datamanager_list, merge_value_type=None, k_folds=5, seed=3
    # )
    # multiple_dm.merge()

    ########################################## - ##########################################

    # # Imputer
    # vae_imputer = VAEImputer(model_name="ST001212_MetaboliteVAE_E100.pt", verbose=True)

    # # Reconstructions
    # save_reconstructed_csv(dataset=metabolite_dataset, vae_imputer=vae_imputer)

    # # Calculate model performance metrics
    # missed_x = metabolite_dataset._miss_some_data(fill_value=None, mode="full")
    # missed_x_recon = vae_imputer.fit_transform(missed_x)

    # y = metabolite_dataset.data.values

    # # Calculate sample-wise MSEs
    # print("==================== Sample-wise ============================")
    # print("======================= MSEs ================================")
    # missed_mses = np.mean(get_mse(missed_x_recon, y))
    # print(f"Missed MSE = {missed_mses}")

    # # Calculate correlation matrix MSEs (i.e. CM-MSEs)
    # print("================= Correlation Matrix ========================")
    # print("======================= MSEs ================================")
    # missed_mses_matrix = matrix_mse(missed_x_recon, y)
    # print(f"Missed CM-MSE = {missed_mses_matrix}")
