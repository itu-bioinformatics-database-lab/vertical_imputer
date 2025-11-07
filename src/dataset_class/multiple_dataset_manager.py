import random
from typing import List

import torch
from numpy import argmax, argmin

from src.dataset_class.dataset_manager import DatasetManager


class MultipleDatasetManager:
    def __init__(
        self,
        datamanager_list: List[DatasetManager],
        logger=None,
        merge_value_type: str = None,
        k_folds: int = 5,
        seed: int = 3,
    ) -> None:
        assert (
            k_folds >= 2
        ), "Number of folds (k_folds) must be greater than or equal to 2."

        self.datamanager_list = datamanager_list
        self.merge_value_type = merge_value_type
        self.k_folds = k_folds
        self.seed = seed

        self.set_seeds()  # Set seeds for reproducibility
        self.set_features()
        self.set_study_name()
        self.n_features = len(self.feature_names)

        self.logger = logger

    def set_features(self):
        self.feature_names = []
        for datamanager in self.datamanager_list:
            dataset = datamanager.dataset
            self.feature_names += dataset.feature_names
        self.feature_names = sorted(list(set(self.feature_names)))

    def set_study_name(self):
        self.study_name = ""
        for datamanager in self.datamanager_list:
            dataset = datamanager.dataset
            self.study_name = f"{self.study_name}-{dataset.study_name}"

    def merge(self):
        for dm_1 in self.datamanager_list:
            dm_1.merge_start()
            for dm_2 in self.datamanager_list:
                if dm_1 != dm_2:
                    dm_1.merge_add(dm_2, value_type=self.merge_value_type)
            dm_1.merge_finish(self.feature_names)

    def get_min_max_values(self, fold, dataset_id):
        min_for_fold = self.datamanager_list[dataset_id].min_for_fold
        max_for_fold = self.datamanager_list[dataset_id].max_for_fold
        return min_for_fold[fold], max_for_fold[fold]

    def normalize(self, fold, dataset, dataset_id):
        datamanager = self.datamanager_list[dataset_id]
        ds_norm = datamanager.normalize(fold, dataset)
        return ds_norm

    def normalize_test(self, fold, dataset, dataset_id):
        datamanager = self.datamanager_list[dataset_id]
        ds_norm = datamanager.normalize_test(fold, dataset)
        return ds_norm

    def enumarate_train_test_loaders(self, batch_size):
        for dataset_id, datamanager in enumerate(self.datamanager_list):
            dataset = datamanager.dataset

            self.print(f"---------------- STUDY {dataset.study_name} ----------------")

            for (
                fold,
                train_loader,
                test_loader,
                _,
            ) in datamanager.enumarate_train_test_loaders(batch_size=batch_size):
                yield fold, train_loader, test_loader, dataset_id

    @staticmethod
    def _get_points(datamanager, data_point, feature_list, fold):
        total_point = 0
        dp_intersect_columns = []
        dm_intersect_columns = []
        for dp_index, feature in enumerate(feature_list):
            if feature in datamanager.feature_names:
                dm_index = datamanager.feature_names.index(feature)
                dp_value = data_point[dp_index]

                # min_value = datamanager.min_for_fold[fold][dm_index]
                # q1_value = datamanager.q1_for_fold[fold][dm_index]
                # q2_value = datamanager.q2_for_fold[fold][dm_index]
                # q3_value = datamanager.q3_for_fold[fold][dm_index]
                # max_value = datamanager.max_for_fold[fold][dm_index]

                mean_value = datamanager.mean_for_fold[fold][dm_index]
                std_value = datamanager.std_for_fold[fold][dm_index]

                _point = (dp_value - mean_value) / std_value
                _point = _point.abs()
                # _point = 0
                # if min_value <= dp_value and dp_value < q1_value:
                #     _point = 1
                # elif q1_value <= dp_value and dp_value < q2_value:
                #     _point = 2
                # elif q2_value <= dp_value and dp_value < q3_value:
                #     _point = 2
                # elif q3_value <= dp_value and dp_value <= max_value:
                #     _point = 1
                total_point += _point

                # total_point += 0.000000001
                dp_intersect_columns.append(dp_index)
                dm_intersect_columns.append(dm_index)
        if total_point == 0:
            total_point = 10 ^ 10
        return (
            total_point / len(dp_intersect_columns),
            dp_intersect_columns,
            dm_intersect_columns,
        )

    def find_study(self, data, feature_list, fold):
        SET_EMPTY_VALUE = 10 ^ 10
        normalization_map = {}
        points = []
        dp_intersect_columns_list = []
        dm_intersect_columns_list = []
        data_point = data.mean(dim=0)
        for datamanager in self.datamanager_list:
            point, dp_intersect_columns, dm_intersect_columns = self._get_points(
                datamanager=datamanager,
                data_point=data_point,
                feature_list=feature_list,
                fold=fold,
            )
            points.append(point.cpu())
            dp_intersect_columns_list.append(dp_intersect_columns)
            dm_intersect_columns_list.append(dm_intersect_columns)

        not_completed_list = list(range(len(feature_list)))
        while not_completed_list and point != SET_EMPTY_VALUE:
            # dm_index = argmax(points)
            dm_index = argmin(points)
            point = points[dm_index]
            dp_intersect_columns = dp_intersect_columns_list[dm_index]
            dm_intersect_columns = dm_intersect_columns_list[dm_index]
            for dp_column, dm_column in zip(
                dp_intersect_columns.copy(), dm_intersect_columns.copy()
            ):
                if dp_column not in not_completed_list:
                    dp_intersect_columns.remove(dp_column)
                    dm_intersect_columns.remove(dm_column)
                else:
                    not_completed_list.remove(dp_column)

            if dp_intersect_columns:
                datamanager = self.datamanager_list[dm_index]
                normalization_map[datamanager] = {}
                normalization_map[datamanager][
                    "dp_intersect_columns"
                ] = dp_intersect_columns
                normalization_map[datamanager][
                    "dm_intersect_columns"
                ] = dm_intersect_columns
            points[dm_index] = SET_EMPTY_VALUE
        return normalization_map

    def set_seeds(self) -> None:
        """Set random seeds for libraries."""
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)

    def __len__(self):
        """Get the number of datasets inside the manager."""
        return len(self.datamanager_list)

    def print(self, message: str):
        """Log the message if logger is available, otherwise print."""
        if self.logger:
            self.logger.info(message)
        else:
            print(message)
