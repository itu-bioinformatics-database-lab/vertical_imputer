import random
import warnings

import torch
from scipy.stats import boxcox, yeojohnson
from sklearn.model_selection import KFold

from src.dataset_class.metabolight_dataset import MetabolightDataset


class DatasetManager:
    def __init__(
        self,
        dataset: MetabolightDataset,
        normalization_mode: str,
        lookup_dm=None,
        k_folds: int = 5,
        seed: int = 1773,
    ) -> None:
        assert (
            k_folds >= 2
        ), "Number of folds (k_folds) must be greater than or equal to 2."

        assert (
            k_folds < dataset.n_instances
        ), f"Number of folds (k_folds) must be less than number of instance for study: {dataset.study_name}."

        # Filter out PyTorch warnings
        warnings.filterwarnings("ignore", category=UserWarning, module="torch")

        self.dataset = dataset
        self.normalization_mode = normalization_mode
        self.lookup_dm = lookup_dm
        self.k_folds = k_folds
        self.seed = seed

        self.set_seeds()  # Set seeds for reproducibility

        self.feature_names = self.dataset.feature_names
        self.study_name = self.dataset.study_name

        self.n_features = len(self.feature_names)

        self.init_cross_validation_indexes()
        self.init_stats()

    def init_cross_validation_indexes(self):
        self.kfold = KFold(n_splits=self.k_folds, shuffle=True, random_state=self.seed)

    def init_stats(self):
        q = torch.tensor([0, 0.25, 0.5, 0.75, 1], device=self.dataset.device)

        self.min_for_fold = []
        self.q1_for_fold = []
        self.q2_for_fold = []
        self.q3_for_fold = []
        self.max_for_fold = []

        self.mean_for_fold = []
        self.std_for_fold = []

        for _, (train_ids, _) in enumerate(self.kfold.split(self.dataset)):
            # TODO x ten mean aliyorum, bizim bosalttigimiz bolgelerde var
            # burda dolu olan yani y yi mi kullanmak lazim emin olamadim.
            # bizim bos biraktiklarimiza 0 vermezsek ek bir filtreleme daha gerekecek
            train_values = self.dataset[train_ids][0]
            org_empty_mask = self.dataset[train_ids][2]
            # label_mask = self.dataset[train_ids][3]
            # mask = org_empty_mask & label_mask
            mask = org_empty_mask

            min_values = []
            q1_values = []
            q2_values = []
            q3_values = []
            max_values = []

            mean_values = []
            std_values = []

            for col_index in range(train_values.shape[1]):
                temp_tensor = train_values[:, col_index][mask[:, col_index]]
                if len(temp_tensor) == 0:
                    temp_tensor = train_values[:, col_index]
                quantiles = torch.quantile(temp_tensor, q)
                min_values.append(quantiles[0])
                q1_values.append(quantiles[1])
                q2_values.append(quantiles[2])
                q3_values.append(quantiles[3])
                max_values.append(quantiles[4])

                mean_values.append(torch.mean(temp_tensor))
                std_values.append(torch.std(temp_tensor))

            min_values = torch.tensor(min_values, device=self.dataset.device)
            q1_values = torch.tensor(q1_values, device=self.dataset.device)
            q2_values = torch.tensor(q2_values, device=self.dataset.device)
            q3_values = torch.tensor(q3_values, device=self.dataset.device)
            max_values = torch.tensor(max_values, device=self.dataset.device)

            mean_values = torch.tensor(mean_values, device=self.dataset.device)
            std_values = torch.tensor(std_values, device=self.dataset.device)

            self.min_for_fold.append(min_values)
            self.q1_for_fold.append(q1_values)
            self.q2_for_fold.append(q2_values)
            self.q3_for_fold.append(q3_values)
            self.max_for_fold.append(max_values)

            self.mean_for_fold.append(mean_values)
            self.std_for_fold.append(max_values)

    def get_min_max_values(self, fold, dataset_id=None):
        return self.min_for_fold[fold], self.max_for_fold[fold]

    def get_mean_values(self, fold, dataset_id=None):
        return self.mean_for_fold[fold]

    def get_std_values(self, fold, dataset_id=None):
        return self.std_for_fold[fold]

    def normalize(self, fold, dataset, dataset_id=None):
        # Get fold statistics
        min_values, max_values = self.get_min_max_values(fold)
        mean_values = self.get_mean_values(fold)
        std_values = self.get_std_values(fold)

        # Adjust data range, avoid overflow
        data_range = max_values - min_values
        data_range[data_range == 0] = 1.0

        if self.normalization_mode == "min-max":
            # Option: 1
            ds_norm = (dataset - min_values) / (data_range)
            # ds_norm += 1

            # Option: 2
            # ds_norm = (dataset - min_values) / (data_range + 1e-8)
            # ds_norm += 1

        elif self.normalization_mode == "mean-centering":
            ds_norm = dataset - mean_values

        elif self.normalization_mode == "standard-scaler":
            ds_norm = (dataset - mean_values) / std_values

        elif self.normalization_mode == "pareto-scaler":
            ds_norm = (dataset - mean_values) / torch.sqrt(std_values)

        elif self.normalization_mode == "range-scaler":
            ds_norm = (dataset - mean_values) / (data_range)

        elif self.normalization_mode == "vast-scaler":
            ds_norm = ((dataset - mean_values) / std_values) * (
                mean_values / std_values
            )

        elif self.normalization_mode == "level-scaler":
            ds_norm = (dataset - mean_values) / mean_values

        elif self.normalization_mode == "log":
            ds_norm = torch.log(dataset)
        elif self.normalization_mode == "log2":
            ds_norm = torch.log2(dataset)
        elif self.normalization_mode == "log10":
            ds_norm = torch.log10(dataset)

        elif self.normalization_mode == "power-transform":
            raise NotImplementedError

        elif self.normalization_mode == "box-cox":
            ds_norm, _ = boxcox(dataset.cpu().numpy().reshape(-1))
            ds_norm = ds_norm.reshape(dataset.shape)
            ds_norm = torch.tensor(ds_norm, dtype=dataset.dtype, device=dataset.device)

        elif self.normalization_mode == "yeo-johnson":
            ds_norm, _ = yeojohnson(dataset.cpu().numpy().reshape(-1))
            ds_norm = ds_norm.reshape(dataset.shape)
            ds_norm = torch.tensor(ds_norm, dtype=dataset.dtype, device=dataset.device)

        else:
            raise ValueError("Invalid mode. Please choose a valid normalization mode.")

        return ds_norm

    def normalize_test(self, fold, dataset, dataset_id=None):
        normalization_map = self.lookup_dm.find_study(dataset, self.feature_names, fold)
        for datamanager, column_dict in normalization_map.items():
            dp_intersect_columns = column_dict["dp_intersect_columns"]
            dm_intersect_columns = column_dict["dm_intersect_columns"]
            ds_norm = datamanager.normalize(fold, dataset)
            dataset[:, dp_intersect_columns] = ds_norm[:, dm_intersect_columns]

        return dataset

    def enumarate_train_test_loaders(self, batch_size):
        for fold, (train_ids, test_ids) in enumerate(self.kfold.split(self.dataset)):
            # Sample elements randomly from a given list of ids, no replacement.
            train_subsampler = torch.utils.data.SubsetRandomSampler(train_ids)
            test_subsampler = torch.utils.data.SubsetRandomSampler(test_ids)

            # Define data loaders for training and testing data in this fold
            train_loader = torch.utils.data.DataLoader(
                self.dataset,
                batch_size=batch_size,
                sampler=train_subsampler,
            )
            test_loader = torch.utils.data.DataLoader(
                self.dataset,
                batch_size=batch_size,
                sampler=test_subsampler,
            )

            yield fold, train_loader, test_loader, None

    def merge_start(self):
        self.dataset.restart()

    def merge_add(self, datamanager, value_type=None):
        self.dataset.add(datamanager.dataset, value_type)

    def merge_finish(self, feature_names):
        self.dataset.set_data_columns(feature_names)
        self.feature_names = feature_names
        self.dataset.init()

        self.init_stats()

    def set_seeds(self) -> None:
        """Set random seeds for libraries."""
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)

    def __len__(self):
        """Get the number of dataset inside the manager."""
        return 1
