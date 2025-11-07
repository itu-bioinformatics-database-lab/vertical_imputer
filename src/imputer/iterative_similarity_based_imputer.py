import os

import numpy as np
import pandas as pd
import torch
from sklearn.base import TransformerMixin
from sklearn.impute import SimpleImputer

from src.dataset_class.metabolight_dataset import MetabolightDataset

# TODO: Manipulate the size of the incoming dataset.
# TODO: Make prediction based on a single model.
# TODO: Make prediction with multiple models.
# TODO: Calculate Jaccard weight for each imputation result.


class IterativeSimilarityImputer(TransformerMixin):
    """Iterative Similarity-based VAE Imputer based on Jaccard similarity"""

    def __init__(
        self, model_dir: str, model_memory_dir: str, verbose: bool = True
    ) -> None:
        self.model_dir = model_dir
        self.model_memory_dir = model_memory_dir
        self.verbose = verbose

        self.models = self.load_models(model_dir)
        self.model_names = self.models.keys()

        self.study_features = self.load_study_memory(model_memory_dir)
        self.model_features = self.set_model_features()

        # Incoming data variables
        self.data_origin = None
        self.data_origin_features = None
        self.data_origin_indices = None
        self.data_origin_missing_mask = None
        self.data_jaccard_map = None

    #################################### LOAD MODELS ####################################

    def load_models(self, model_dir: str) -> dict:
        """Loads all .pt models from the given directory."""
        model_files = [f for f in os.listdir(model_dir) if f.endswith(".pt")]
        models = {}

        for file in model_files:
            model_path = os.path.join(model_dir, file)
            try:
                model = torch.load(model_path)
                model.eval()  # set to eval mode
                model_name = file.replace(".pt", "")
                model_name = model_name[1:]  # remove - at the beginning
                models[model_name] = model
                if self.verbose:
                    print(f"Loaded model: {model_name}")
            except Exception as e:
                if self.verbose:
                    print(f"Failed to load model {file}: {e}")

        if self.verbose:
            print(f"Loaded {len(models.keys())} models from the input directory.")

        return models

    def load_study_memory(self, memory_dir: str) -> dict:
        """Loads the model memory, the feature set required for prediction."""
        study_features = {}

        study_files = [f for f in os.listdir(memory_dir) if f.endswith(".csv")]

        for study_file in study_files:
            study_path = os.path.join(memory_dir, study_file)
            try:
                study_name = study_file.replace(".csv", "")

                metabolite_dataset = MetabolightDataset(
                    file_path=study_path,
                    fill_na_mode="knn",
                    train_test_split=False,
                    simulate_missing=True,
                    fill_value=0,
                    min_missing_th=0.1,
                    max_missing_th=0.2,
                    batch_size=16,
                    seed=1773,
                    verbose=self.verbose,
                )

                # Record study features
                study_features[study_name] = metabolite_dataset.feature_names

                if self.verbose:
                    print(f"Loaded study: {study_name}")
            except Exception as e:
                if self.verbose:
                    print(f"Failed to load study {study_file}: {e}")

        return study_features

    def set_model_features(self) -> dict:
        model_features = {model_name: [] for model_name in self.model_names}

        for model_name in model_features.keys():
            study_part = model_name.split("_")[0]
            study_names = study_part.split("-")

            for study_name in study_names:
                # Append study feature names to model feature names
                for feature in self.study_features[study_name]:
                    model_features[model_name].append(feature)

            # Handle duplicate features
            model_features[model_name] = sorted(list(set(model_features[model_name])))

            if self.verbose:
                exp_feature_len = len(model_features[model_name])
                print(
                    f"Setting features for model {model_name}, total {exp_feature_len} features."
                )

        return model_features

    def set_jaccard_map(self) -> dict:
        """
        Calculate the Jaccard weights between incoming data and all the models.
        Return a dictionary containing sorted model, score pairs.
        """
        data_jaccard_map = {}

        for model, model_features in self.model_features.items():
            # Calculate jaccard sim between data and models
            sim = self.jaccard_similarity(model_features, self.data_origin_features)
            data_jaccard_map[model] = sim

        # Sort the jaccard map
        sorted_imputer_jaccard_map = sorted(
            data_jaccard_map.items(), key=lambda item: item[1], reverse=True
        )
        sorted_imputer_jaccard_map = dict(sorted_imputer_jaccard_map)

        return sorted_imputer_jaccard_map

    def set_data_info(self, X: pd.DataFrame) -> None:
        self.data_origin = X
        self.data_origin_features = X.columns
        self.data_origin_indices = X.index
        self.data_origin_missing_mask = X.isna()

    #################################### PREDICTION ####################################

    def fit(self, X: pd.DataFrame, model_name: str) -> pd.DataFrame:
        """Fit the incoming data ready to be imputed with VAE models."""
        # Record info about incoming data
        # self.data_origin = X
        # self.data_origin_features = X.columns
        # self.data_origin_indices = X.index
        # self.data_origin_missing_mask = X.isna()
        missing_mask_dict = {
            (i, col): 0.0
            for i in self.data_origin_indices
            for col in self.data_origin_features
            if self.data_origin_missing_mask.at[i, col]
        }

        # Choose a model
        model_features = self.model_features[model_name]

        # Fill with initial zeroes
        simple_imputer = SimpleImputer(strategy="constant", fill_value=0)
        X = simple_imputer.fit_transform(X)
        X = pd.DataFrame(
            X, columns=self.data_origin_features, index=self.data_origin_indices
        )

        # Align features
        incoming_features = list(X.columns)
        missing_features = [f for f in model_features if f not in incoming_features]
        extra_features = [f for f in incoming_features if f not in model_features]

        # Add missing features with random values between 0 and 1
        for feature in missing_features:
            X[feature] = np.random.uniform(0.0, 1.0, size=X.shape[0])

        # Trim extra features
        X = X.drop(columns=extra_features)

        # Reorder columns to match model features
        X_fitted = X[model_features]

        return X_fitted, missing_mask_dict

    def transform(
        self, X: pd.DataFrame, missing_mask_dict: dict, model_name: str
    ) -> pd.DataFrame:
        """Transform the initial dataset"""
        X_tensor = torch.Tensor(X.values)

        # Prediction with model
        with torch.no_grad():
            recon_outputs, _, _ = self.models[model_name](X_tensor)
            recon_x = recon_outputs.detach().cpu().numpy()

        # Expanded data
        X_imputed = pd.DataFrame(recon_x, columns=X.columns, index=X.index)

        # Update the missing values map
        for (i, col), _ in missing_mask_dict.items():
            if i in X_imputed.index and col in X_imputed.columns:
                missing_mask_dict[(i, col)] = X_imputed.at[i, col]

        # BUG: Orijinal datadaki her feature modelde var
        # BUG: Orijinal datadataki her feature, modelde yok
        X_imputed = self.data_origin
        for (i, col), _ in missing_mask_dict.items():
            X_imputed.at[i, col] = missing_mask_dict[(i, col)]

        return X_imputed, missing_mask_dict

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        X = self.transform(self.fit(X))
        return X

    #################################### ALL MODELS ####################################

    # def fit_all(self, X: pd.DataFrame) -> None:
    #     """Fit the data with respect to all models."""
    #     # Exrtact data info for once
    #     self.set_data_info(X)
    #     self.missing_mask_dict_all_models = {}
    #     self.x_fitted_map = {}

    #     for model_name in self.model_names:
    #         print(f"Fitting the data for model: {model_name}")
    #         # Fit
    #         X_fitted = self.fit(X, model_name=model_name)
    #         # Record
    #         self.x_fitted_map[model_name] = X_fitted
    #         # Update
    #         self.missing_mask_dict_all_models[model_name] = self.missing_mask_dict

    # def transform_all(self) -> pd.DataFrame:
    #     """
    #     Transform the data based on all models. Weighted Jaccard averages are calculated.
    #     """
    #     # Calculate Jaccard score
    #     self.data_jaccard_map = self.set_jaccard_map()
    #     # Set transformation map
    #     self.x_transformed_map = {}

    #     # Placeholder for the final imputed DataFrame
    #     final_imputed = self.data_origin.copy()

    #     for model_name, x_fitted in self.x_fitted_map.items():
    #         print(f"Transforming the data for model: {model_name}")
    #         # Transform
    #         X_transformed = self.transform(x_fitted, model_name=model_name)
    #         # Record
    #         self.x_transformed_map[model_name] = X_transformed
    #         # Update
    #         self.missing_mask_dict_all_models[model_name] = self.missing_mask_dict

    #     # Initialize a dictionary to store the weighted sum and total weights
    #     weighted_sums = {
    #         (i, col): 0.0
    #         for i in self.data_origin_indices
    #         for col in self.data_origin_features
    #         if self.data_origin_missing_mask.at[i, col]
    #     }
    #     total_weights = {
    #         (i, col): 0.0
    #         for i in self.data_origin_indices
    #         for col in self.data_origin_features
    #         if self.data_origin_missing_mask.at[i, col]
    #     }

    #     # Calculate weighted sums and total weights
    #     for model_name, missing_mask_dict in self.missing_mask_dict_all_models.items():
    #         weight = self.data_jaccard_map[model_name]
    #         for (i, col), value in missing_mask_dict.items():
    #             if value != 0.0:
    #                 weighted_sums[(i, col)] += weight * value  # pay
    #                 total_weights[(i, col)] += weight  # payda

    #     # Calculate the final weighted averages and fill the final_imputed DataFrame
    #     for (i, col), weighted_sum in weighted_sums.items():
    #         if total_weights[(i, col)] != 0.0:
    #             final_imputed.at[i, col] = weighted_sum / total_weights[(i, col)]

    #     return final_imputed

    #################################### BEST N MODELS ####################################
    def fit_n(self, X: pd.DataFrame, n: int = 3) -> None:
        """Fit the data with respect to best n models."""
        self.missing_mask_dict_all_models = {}
        self.x_fitted_map = {}

        # Exrtact data info for once
        self.set_data_info(X)
        self.data_jaccard_map = self.set_jaccard_map()

        # Select models to fit
        models_to_fit = list(self.data_jaccard_map.keys())[:n]

        for model_name in models_to_fit:
            print(f"APPROACH-2: Fitting the data for model: {model_name}")
            # Fit
            X_fitted, missing_mask_dict = self.fit(X, model_name=model_name)
            # Record
            self.x_fitted_map[model_name] = X_fitted
            # Update
            self.missing_mask_dict_all_models[model_name] = missing_mask_dict

    def transform_n(self) -> pd.DataFrame:
        """Transform the data based on n models."""
        # Set transformation map
        self.x_transformed_map = {}

        # Placeholder for the final imputed DataFrame
        final_imputed = self.data_origin.copy()

        for model_name, x_fitted in self.x_fitted_map.items():
            print(f"APPROACH-2: Transforming the data for model: {model_name}")
            # Choose mask dict
            missing_mask_dict = self.missing_mask_dict_all_models[model_name]
            # Transform
            X_transformed, missing_mask_dict = self.transform(
                x_fitted, missing_mask_dict, model_name
            )
            # Record
            self.x_transformed_map[model_name] = X_transformed
            # Update
            self.missing_mask_dict_all_models[model_name] = missing_mask_dict

        # Initialize a dictionary to store the weighted sum and total weights
        weighted_sums = {
            (i, col): 0.0
            for i in self.data_origin_indices
            for col in self.data_origin_features
            if self.data_origin_missing_mask.at[i, col]
        }
        total_weights = {
            (i, col): 0.0
            for i in self.data_origin_indices
            for col in self.data_origin_features
            if self.data_origin_missing_mask.at[i, col]
        }

        # Calculate weighted sums and total weights
        for model_name, mask_dict in self.missing_mask_dict_all_models.items():
            weight = self.data_jaccard_map[model_name]
            for (i, col), value in mask_dict.items():
                if value != 0.0:
                    weighted_sums[(i, col)] += weight * value  # pay
                    total_weights[(i, col)] += weight  # payda

        # Calculate the final weighted averages and fill the final_imputed DataFrame
        for (i, col), weighted_sum in weighted_sums.items():
            if total_weights[(i, col)] != 0.0:
                final_imputed.at[i, col] = weighted_sum / total_weights[(i, col)]

        return final_imputed

    #################################### UTILITY ####################################

    @staticmethod
    def jaccard_similarity(lst1: list, lst2: list) -> float:
        """Calculate the Jaccard similarity between two lists.
        Maximum value can be 1 , minimum value can be 0."""
        set1 = set(lst1)
        set2 = set(lst2)

        intersection_size = len(set1.intersection(set2))
        union_size = len(set1.union(set2))

        similarity = intersection_size / union_size if union_size != 0 else 0
        return similarity
