import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.model_selection import train_test_split
from torch.masked import MaskedTensor

from src.dataset_class.base_imputable_dataset import BaseImputableDataset


class MetabolightDataset(BaseImputableDataset):
    USER_ID_COLUMN_NAME = "Factors"

    def __init__(
        self,
        file_path: str,
        fill_original: bool = True,
        fill_na_mode: str = "random",
        train_test_split: bool = False,
        simulate_missing: bool = True,
        fill_value=0,
        min_missing_th: float = None,
        max_missing_th: float = None,
        batch_size: int = 16,
        vae_multiplier: int = None,
        seed: int = 1,
        verbose: bool = True,
    ) -> None:
        """
        Initialize the MetabolightDataset.

        Parameters:
        - file_path (str): Path to the dataset file.
        - fill_na_mode(str): Mode to fill original NA values in data.
        - train_test_split (bool): If True, split data into train and test sets.
        - simulate_missing (bool): If True, generate random missingness in data.
        - fill_value (float): Value used to generate missing data.
        - min_missing_th (float): Minimum missing data threshold.
        - max_missing_th (float): Maximum missing data threshold.
        - batch_size (int): Batch size for DataLoader.
        - vae_multiplier (int): Multiplier for VAE data.
        - seed (int): Random seed for reproducibility.
        - verbose (bool): Verbosity for printing messages.
        """

        super(MetabolightDataset, self).__init__(
            min_missing_th=min_missing_th,
            max_missing_th=max_missing_th,
            verbose=verbose,
            batch_size=batch_size,
            vae_multiplier=vae_multiplier,
            seed=seed,
            fill_value=fill_value,
        )

        self.file_path = file_path
        self.study_name = (
            os.path.basename(self.file_path).split("/")[-1].replace(".csv", "")
        )
        self.fill_original = fill_original
        self.fill_na_mode = fill_na_mode
        self.simulate_missing = simulate_missing
        self.train_test_split = train_test_split

        self.device = self.__get_device()  # Get device for tensor operations
        self.set_seeds()  # Set seeds for reproducibility

        self.data = None
        self.start()
        self.init()

    def start(self):
        self.load_data()

    def restart(self):
        self.start()

    def set_data_columns(self, columns):
        self.data = self.data[columns]
        self.feature_names = list(self.data.columns)

    def init(self):
        self.feature_names = list(self.data.columns)
        self.n_instances = self.data.shape[0]
        self.n_features = self.data.shape[1]
        self.mask = self.data.isna()  # Hold mask for real missing values
        self.missing_ratio = self.mask.sum().sum() / (
            self.n_instances * self.n_features
        )

        if self.verbose:
            print(f"DATASET: Loaded data from path: {self.file_path}")
            print(
                f"DATASET: {self.study_name} has shape: {self.data.shape} --> {self.n_instances} patients and {self.n_features} metabolites with {self.missing_ratio * 100:.2f}% missing ratio."
            )

        # Fill original missing values in dataset
        if self.fill_original:
            if self.mask.sum().sum():  # Check if there are any real missing values
                self.fill_original_na(mode=self.fill_na_mode)

        # Split data into train and test sets
        if self.train_test_split:
            self.vae_train_test_split(split_ratio=0.15, seed=self.seed)

        # Dont simulate missing data, simulate index
        if self.simulate_missing:
            if not self.train_test_split:
                self.set_miss_data(mode="full")
            else:
                self.set_miss_data(mode="train")
                self.set_miss_data(mode="test")

            # Convert data to DataLoader class
            self.create_vae_dataloader(train_test_split=self.train_test_split)

    ################################# STEP: LOAD DATA #################################

    def load_data(self):
        if self.file_path is None:
            raise ValueError(
                f"{self.file_path = }, please give a data directory to load."
            )

        # Read data with csv library
        self.data = pd.read_csv(self.file_path)

        # Bugfix KeyError
        if self.USER_ID_COLUMN_NAME in self.data.columns:
            self.data = self.data.set_index(self.USER_ID_COLUMN_NAME)

        # Dataset information
        self._original_feature_names = list(self.data.columns)
        self.data.columns = [column_name.lower() for column_name in self.data.columns]
        self.original_columns = self.data.columns

    def add(self, dataset, value_type=None):
        for column_name in dataset.original_columns:
            if not column_name in self.data.columns:
                if value_type is None:
                    self.data[column_name] = value_type
                else:
                    self.data[column_name] = value_type[column_name]

    ################################# STEP: FILL NA #################################

    def _get_column_min_value(self, column_name: str):
        if column_name in self.original_columns:
            return self.data[column_name].min()
        else:
            return 0.0

    def _get_column_max_value(self, column_name: str):
        if column_name in self.original_columns:
            return self.data[column_name].max()
        else:
            return 1.0

    def _get_random_fill_values(self) -> dict:
        """
        Get random fill values between column 0 and 1 for columns not marked as original.
        """
        fill_values = {
            column_name: self.data[column_name].apply(
                lambda x: np.random.uniform(0.0, 1.0) if pd.isnull(x) else x
            )
            for column_name in self.data.columns
            if column_name not in self.original_columns
        }
        return fill_values

    def fill_original_na(self, mode: str = "random"):
        """
        Fill missing values in the original dataframe.

        Parameters:
        - mode (str): Options:
                      `mean` to fill with column means,
                      `median` to fill with column medians,
                      `hm` to fill with half of the minimum value,
                      `random` to fill with random values between column min and column max,
                      `knn`to fill with scikit learn's KNNImputer class
        """
        # First fill enxpanded full NaN values with random float values
        fill_values = self._get_random_fill_values()
        self.data = self.data.fillna(value=fill_values)

        if mode == "mean":
            # Calculate column means
            fill_values = {
                column_name: self.data[column_name].mean()
                for column_name in self.original_columns
            }
            self.data = self.data.fillna(value=fill_values)
        elif mode == "median":
            # Calculate column medians
            fill_values = {
                column_name: self.data[column_name].median()
                for column_name in self.original_columns
            }
            self.data = self.data.fillna(value=fill_values)
        elif mode == "hm":
            # Calculate column half-minumum (HM)
            fill_values = {
                column_name: self.data[column_name].min() / 2
                for column_name in self.original_columns
            }
            self.data = self.data.fillna(value=fill_values)
        elif mode == "random":
            # Fill with different random values between column min and max
            fill_values = {
                column_name: self.data[column_name].apply(
                    lambda x: np.random.uniform(
                        self._get_column_min_value(column_name=column_name),
                        self._get_column_max_value(column_name=column_name),
                    )
                    if pd.isnull(x)
                    else x
                )
                for column_name in self.data.columns
            }
            self.data = self.data.fillna(value=fill_values)
        elif mode == "knn":
            imputer = KNNImputer(n_neighbors=5)
            self.data = pd.DataFrame(
                imputer.fit_transform(self.data), columns=self.data.columns
            )
        elif mode == "rf":
            rf_estimator = RandomForestRegressor(
                n_estimators=4,
                max_depth=10,
                bootstrap=True,
                max_samples=0.5,
                n_jobs=2,
                random_state=self.seed,
            )
            imputer = IterativeImputer(estimator=rf_estimator, random_state=self.seed)
            self.data = pd.DataFrame(
                imputer.fit_transform(self.data), columns=self.data.columns
            )
        else:
            raise ValueError(
                "Invalid mode. Supported modes are 'mean', 'median', 'hm', 'random', 'knn', 'rf'."
            )

        if self.verbose:
            print(f"DATASET: NA values filled using {mode} imputation.")

    ################################# STEP: SPLIT DATA #################################

    def vae_train_test_split(self, split_ratio: float = 0.15, seed: int = 1) -> None:
        """
        Split the data into `self.train_data` and `self.test_data` sets.

        This function uses the `train_test_split` method from scikit-learn to partition
        the data into two sets. Also keep empty values with `self.train_mask` and
        `self.test_mask`.

        Parameters:
        - split_ratio (float): The ratio of the test set size. Should be between 0.0 and 1.0.
        - seed (int): Seed for random number generation.
        """
        # Check if split ratio is within valid range
        if not 0.0 <= split_ratio <= 1.0:
            raise ValueError("Invalid split_ratio. It should be between 0.0 and 1.0.")

        self.train_data, self.test_data = train_test_split(
            self.data, test_size=split_ratio, random_state=seed
        )

        # Keep train and test set masks
        self.train_mask = self.train_data.isna()
        self.test_mask = self.test_data.isna()

        if self.verbose:
            train_perc = (1 - split_ratio) * 100
            test_perc = split_ratio * 100
            print(
                f"DATASET: Splitted data into {train_perc:.2f}% train and {test_perc:.2f}% test sets."
            )
            print(f"DATASET: Train data has shape: {self.train_data.shape}")
            print(f"DATASET: Test data has shape: {self.test_data.shape}")

    ################################# STEP: MISS SOME VALUES #################################

    def _get_random_indicies(self, mode: str = "full"):
        """
        Get random indices for cells in the tabular data.

        Parameters:
        - mode (str): Mode for selecting data ('full', 'train', 'test').

        Returns:
        - list: List of randomly selected indices.
        """
        if (self.min_missing_th is None) or (self.max_missing_th is None):
            raise ValueError(f"Incorrect threshold values.")

        if mode == "full":
            mask = self.mask
        elif mode == "train":
            mask = self.train_mask
        elif mode == "test":
            mask = self.test_mask

        locations = np.where(~mask)
        locations = [
            (index, column) for index, column in zip(locations[0], locations[1])
        ]

        n_notna_size = len(locations)
        min_size = int(n_notna_size * self.min_missing_th)
        max_size = int(n_notna_size * self.max_missing_th)
        size = random.randint(min_size, max_size)

        return random.sample(locations, k=size)

    def _miss_some_data(self, fill_value=0, mode: str = "full"):
        """
        Manipulate given data by changing some values to fill_value.

        Parameters:
        - fill_value: The value to fill in selected cells.
        - mode (str): Mode for selecting data ('full', 'train', 'test').

        Returns:
        - label_mask (np.ndarray): Indices of generated missingness.
        """

        if mode == "full":
            data = self.data.copy()
        elif mode == "train":
            data = self.train_data.copy()
        elif mode == "test":
            data = self.test_data.copy()

        self.selected_cells = self._get_random_indicies(mode=mode)

        # Create a boolean mask indicating the presence of missing values
        label_mask = np.zeros(data.shape, dtype=bool)

        for cell in self.selected_cells:
            label_mask[cell] = True

        if self.verbose:
            data_missing_perc = (
                len(self.selected_cells) / (data.shape[0] * data.shape[1]) * 100
            )
            print(
                f"DATASET: SIMULATE: Created random missing indices in {mode} data with {data_missing_perc:.2f}% missing ratio."
            )

        return label_mask

        # Don't generate missing values
        # for cell in self.selected_cells:
        #     data.iloc[cell] = fill_value

        # if self.verbose:
        #     data_missing_perc = (
        #         len(self.selected_cells) / (data.shape[0] * data.shape[1]) * 100
        #     )
        #     print(
        #         f"DATASET: SIMULATE: Created random missingness in {mode} data with {data_missing_perc:.2f}% missing ratio."
        #     )

        # return data

    def set_miss_data(self, mode: str = "full") -> None:
        if mode == "full":
            self.x, self.y, self.mask_tensor, self.label_mask_tensor = (
                None,
                None,
                None,
                None,
            )

            if len(self.data) > 0:
                # self.x = self._miss_some_data(mode="full")
                self.x = self.data
                self.y = self.data
                self.label_mask = self._miss_some_data(mode="full")

                self.x = torch.tensor(
                    self.x.values, device=self.device, dtype=torch.float32
                )
                self.y = torch.tensor(
                    self.y.values, device=self.device, dtype=torch.float32
                )
                self.mask_tensor = torch.tensor(
                    ~self.mask.values,
                    device=self.device,
                    dtype=torch.bool,  # TODO bu kisim bool int casting yapilabilir belki
                )
                self.label_mask_tensor = torch.tensor(
                    ~self.label_mask,
                    device=self.device,
                    dtype=torch.bool,
                )

        elif mode == "train":
            (
                self.x_train,
                self.y_train,
                self.train_mask_tensor,
                self.train_label_mask_tensor,
            ) = (None, None, None, None)

            if len(self.train_data) > 0:
                # self.x_train = self._miss_some_data(mode="train")
                self.x_train = self.train_data
                self.y_train = self.train_data
                self.train_label_mask = self._miss_some_data(mode="train")

                self.x_train = torch.tensor(
                    self.x_train.values, device=self.device, dtype=torch.float32
                )
                self.y_train = torch.tensor(
                    self.y_train.values, device=self.device, dtype=torch.float32
                )
                self.train_mask_tensor = torch.tensor(
                    ~self.train_mask.values,
                    device=self.device,
                    dtype=torch.bool,
                )
                self.train_label_mask_tensor = torch.tensor(
                    ~self.train_label_mask,
                    device=self.device,
                    dtype=torch.bool,
                )

        elif mode == "test":
            (
                self.x_test,
                self.y_test,
                self.test_mask_tensor,
                self.test_label_mask_tensor,
            ) = (None, None, None, None)

            if len(self.test_data) > 0:
                # self.x_test = self._miss_some_data(mode="test")
                self.x_test = self.test_data
                self.y_test = self.test_data
                self.test_label_mask = self._miss_some_data(mode="test")

                self.x_test = torch.tensor(
                    self.x_test.values, device=self.device, dtype=torch.float32
                )
                self.y_test = torch.tensor(
                    self.y_test.values, device=self.device, dtype=torch.float32
                )
                self.test_mask_tensor = torch.tensor(
                    ~self.test_mask.values,
                    device=self.device,
                    dtype=torch.bool,
                )
                self.test_label_mask_tensor = torch.tensor(
                    ~self.test_label_mask,
                    device=self.device,
                    dtype=torch.bool,
                )

    def create_vae_dataloader(self, train_test_split: bool = False) -> None:
        """
        Create VAE (Variational Autoencoder) dataloaders.

        Parameters:
        - train_test_split (bool): Different scenarios for train test split
        """
        if not train_test_split:
            assert hasattr(self, "x"), "Attribute 'x' is required for missing data."
            assert hasattr(self, "y"), "Attribute 'y' is required for original data."

            dataset = torch.utils.data.TensorDataset(self.x, self.y)
            self.vae_dataloader = torch.utils.data.DataLoader(
                dataset, batch_size=self.batch_size, shuffle=True
            )
        else:
            assert hasattr(self, "x_train") and hasattr(
                self, "y_train"
            ), "Train data is required."
            assert hasattr(self, "x_test") and hasattr(
                self, "y_test"
            ), "Test data is required."

            train_dataset = torch.utils.data.TensorDataset(self.x_train, self.y_train)
            test_dataset = torch.utils.data.TensorDataset(self.x_test, self.y_test)

            self.vae_train_dataloader = torch.utils.data.DataLoader(
                train_dataset, batch_size=self.batch_size, shuffle=True
            )
            self.vae_test_dataloader = torch.utils.data.DataLoader(
                test_dataset, batch_size=len(self.test_data), shuffle=False
            )

    ################################# UTILITY #################################

    def __get_device(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.verbose:
            print(f"DATASET: PyTorch: Data tensors will be created on device {device}.")
        return device

    def set_seeds(self) -> None:
        """Set random seeds for libraries."""
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)

    def __getitem__(self, index):
        # TODO masked_x yerine x ve mask dondurup kullandigimiz yerde birslestirsek daha temiz olabilir,
        # mask bool olmali,
        # bu sekilde olma sebebi masked olayi her yerde desteklenmiyor.
        return (
            self.x[index].detach().clone(),
            self.y[index].detach().clone(),
            self.mask_tensor[index].detach().clone(),
            self.label_mask_tensor[index].detach().clone(),
        )

    def __len__(self):
        return self.n_instances

    def set_relation_studies(self, intersect_columns_map, relation_df):
        self.intersect_columns_map = intersect_columns_map
        self.relation_df = relation_df

    @staticmethod
    def convert_masked_tensor(data, mask) -> MaskedTensor:
        masked_data = torch.masked.masked_tensor(data, mask)
        return masked_data
