import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from src.utils.torch_utils import get_device
from utils.constants import DATASET_ROOT_PATH
from utils.io_utils import load_json


class BaseImputableDataset(Dataset):
    USER_ID_COLUMN_NAME = "Factors"

    def __init__(
        self,
        min_missing_th: float = None,
        max_missing_th: float = None,
        verbose=True,
        batch_size=16,
        vae_multiplier=8,
        seed=1,
        fill_value=0,
    ) -> None:
        super(BaseImputableDataset, self).__init__()

        self.batch_size = batch_size
        self.fill_value = fill_value
        self.max_missing_th = max_missing_th
        self.min_missing_th = min_missing_th
        self.verbose = verbose
        self.batch_size = vae_multiplier
        self.seed = seed

        # Get device for tensor operations
        # self.device = self.__get_device()

        # These part can change with the data
        # self.data = None

        # self.load_data()

        # Split data into train and test sets
        # self.vae_train_test_split()

    def load_data(self):
        if self.file_path is None:
            raise ValueError(
                f"{self.file_path = }, please give a data directory to load."
            )

        # Read data with csv library
        self.data = pd.read_csv(self.file_path)
        self.data = self.data[:-1]  # Last row is the average

        # Tabular data get n_instances, n_features and feature names
        self._feature_names = list(self.data.columns)
        self.n_instances = self.data.shape[0]
        self.n_features = self.data.shape[1] - 1

    def split_data_to_vae_and_cls(self):
        self.vae_data, self.cls_data = train_test_split(
            self.data, test_size=0.5, random_state=1
        )

    def vae_train_test_split(self):
        """
        Split the data into training and testing sets for training a Variational Autoencoder (VAE).

        This function uses the `train_test_split` method from scikit-learn to partition the data into
        two sets
        """
        self.data, self.test_data = train_test_split(
            self.data, test_size=0.2, random_state=1
        )

    # def prepare_vae(self):
    #     # Don't split data as self.vae_data and self.cls_data
    #     # if "Labels" in self.vae_data.columns:
    #     #     self.vae_data = self.vae_data.drop(["Labels"], axis=1)
    #     if self.verbose:
    #         print(f"DATASET: Train data has shape: {self.data.shape}")
    #     self.multiply_vae_data()
    #     self.create_vae_dataloader()

    def multiply_vae_data(self):
        # if self.vae_multiplier is not None:
        #     ind = np.repeat(
        #         np.arange(len(self.vae_data)), self.vae_multiplier
        #     )  # 0,0,0,1,1,1
        #     self.vae_data = self.vae_data.iloc[ind].sample(frac=1)

        if self.vae_multiplier is not None:
            ind = np.repeat(
                np.arange(len(self.data)), self.vae_multiplier
            )  # 0,0,0,1,1,1
            self.data = self.data.iloc[ind].sample(frac=1)

        if self.verbose:
            print(
                f"DATASET: Multiplied train data with multiplier = {self.vae_multiplier} --> {self.data.shape}"
            )

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return self.n_instances

    def __get_device(self):
        device = get_device()
        if self.verbose:
            print(f"PyTorch: Tensors will be created on device {device}.")
        return device

    def __get_random_indicies(self, n_instances, n_features):
        """Get random incides for cells in the tabular data."""
        if (self.min_missing_th is None) or (self.max_missing_th is None):
            raise ValueError(f"Incorrect threshold values.")

        min_size = int(n_instances * n_features * self.min_missing_th)
        max_size = int(n_instances * n_features * self.max_missing_th)
        size = random.randint(min_size, max_size)
        # print("Size:", size)

        selected_columns = np.random.randint(n_features, size=size)
        selected_instances = np.random.randint(n_instances, size=size)

        return selected_instances, selected_columns

    def _miss_some_data(self, data, seed=1, fill_value=0):
        """Manipulate given data, change some of them to 0."""
        random.seed(seed)
        np.random.seed(seed)

        n_instances, n_features = data.shape
        selected_instances, selected_columns = self.__get_random_indicies(
            n_instances, n_features
        )

        if isinstance(data, pd.DataFrame):
            data = data.to_numpy()
            data[selected_instances, selected_columns] = fill_value

        return data

    def create_vae_dataloader(self):
        x = self._miss_some_data(self.vae_data)
        y = self.vae_data.to_numpy()

        x = torch.Tensor(x)
        y = torch.Tensor(y)
        dataset = torch.utils.data.TensorDataset(x, y)

        if self.batch_size is not None:
            self.batch_size = self.batch_size
        else:
            self.batch_size = len(self.vae_data)
        self.vae_dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

    @property
    def cls_x(self):
        x = self.cls_data.drop(["Labels"], axis=1)
        return x

    @property
    def cls_y(self):
        y = self.cls_data["Labels"]
        return y
