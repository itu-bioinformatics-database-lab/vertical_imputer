import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage

from src.dataset_class.base_imputable_dataset import BaseImputableDataset
from src.dataset_class.metabolight_dataset import MetabolightDataset
from src.utils.constants import *
from src.utils.list_utils import *
from src.utils.logging_utils import setup_logger
from src.utils.pandas_utils import *


class MetabolightLargeDataset(BaseImputableDataset):
    def __init__(
        self,
        folder_path: str,
        fill_na_mode: str = "random",
        min_missing_th: float = None,
        max_missing_th: float = None,
        verbose=True,
    ) -> None:
        """
        Initialize a large Metabolight dataset.

        Parameters:
        - folder_path (str): Path to the folder containing study files.
        - fill_na_mode(str): Mode to fill original NA values in data.
        - min_missing_th (float): Minimum missing data threshold.
        - max_missing_th (float): Maximum missing data threshold.
        - verbose (bool): Verbosity for printing messages.
        """
        super(MetabolightLargeDataset, self).__init__(
            min_missing_th=min_missing_th,
            max_missing_th=max_missing_th,
            verbose=verbose,
        )

        self.folder_path = folder_path
        self.fil_na_mode = fill_na_mode
        self._set_study_fnames()  # ST000009.csv
        self._set_study_names()  # ST000009

        self.load_data()

        self._set_unique_metabolite_names()

        # Logger
        self.logger = None

    def _set_study_fnames(self):
        self.study_csv_list = os.listdir(self.folder_path)

    def _set_study_names(self):
        self.study_names = [
            filename.replace(".csv", "") for filename in self.study_csv_list
        ]

    def load_data(self):
        self.metabolight_dataset_list = []
        self.n_instances = 0
        for fname in self.study_csv_list:
            file_path = os.path.join(self.folder_path, fname)
            metabolight_dataset = MetabolightDataset(
                file_path=file_path,
                fill_na_mode=self.fil_na_mode,
                min_missing_th=self.min_missing_th,
                max_missing_th=self.max_missing_th,
                verbose=self.verbose,
                vae_multiplier=self.batch_size,
                seed=self.seed,
                fill_value=self.fill_value,
            )
            self.metabolight_dataset_list.append(metabolight_dataset)
            self.n_instances += len(metabolight_dataset)

    def _set_unique_metabolite_names(self):
        """Set unique metabolite names from the loaded data columns."""
        self.unique_metabolite_names = set()

        for dataset in self.metabolight_dataset_list:
            self.unique_metabolite_names.update(dataset.feature_names)

        if self.verbose:
            print(
                f"LARGE DATASET: There are {len(self.unique_metabolite_names)} unique metabolites."
            )

    def create_intersect_matrix(self):
        for metabolight_dataset_1 in self.metabolight_dataset_list:
            if self.verbose:
                print(
                    f"LARGE DATASET: Creating intersect matrix for dataset: {metabolight_dataset_1.study_name}"
                )
            source_df_list = []
            intersect_columns_map = {}
            for metabolight_dataset_2 in self.metabolight_dataset_list:
                if metabolight_dataset_1 != metabolight_dataset_2:
                    # Intersection
                    intersect_columns = intersection(
                        metabolight_dataset_1.feature_names,
                        metabolight_dataset_2.feature_names,
                    )
                    n_intersect = len(intersect_columns)
                    # Y\X
                    not_include_in_main = (
                        len(metabolight_dataset_1.feature_names) - n_intersect
                    )
                    # X\Y
                    not_include_in_other = (
                        len(metabolight_dataset_2.feature_names) - n_intersect
                    )
                    # Jaccard Similarity
                    jaccard_sim = jaccard_similarity(
                        metabolight_dataset_1.feature_names,
                        metabolight_dataset_2.feature_names,
                    )
                    # Weighted Jaccard Similarity
                    weighted_jaccard = weighted_jaccard_sim(
                        metabolight_dataset_1.data,
                        metabolight_dataset_2.data,
                    )
                    # Barış Can Similarity
                    numerator = n_intersect * (
                        metabolight_dataset_1.n_instances
                        + metabolight_dataset_2.n_instances
                    )
                    denominator = (
                        (not_include_in_main * metabolight_dataset_1.n_instances)
                        + (not_include_in_other * metabolight_dataset_2.n_instances)
                        + numerator
                    )
                    borish_sim = numerator / denominator
                    source_df_list.append(
                        (
                            metabolight_dataset_2.file_path,
                            metabolight_dataset_2.study_name,
                            n_intersect,
                            not_include_in_main,
                            not_include_in_other,
                            jaccard_sim,
                            weighted_jaccard,
                            borish_sim,
                        )
                    )
                    intersect_columns_map[
                        metabolight_dataset_2.file_path
                    ] = intersect_columns
            relation_df = pd.DataFrame(
                source_df_list,
                columns=[
                    "file_path",
                    "study_name",
                    "n_intersect",
                    "not_include_in_main",
                    "not_include_in_other",
                    "jaccard",
                    "weighted_jaccard",
                    "borish",
                ],
            )
            metabolight_dataset_1.set_relation_studies(
                intersect_columns_map, relation_df
            )

    def _merge_study_until_sparsity_threshold(
        self,
        initial_study: MetabolightDataset,
        initial_study_index: int,
        metric: str,
        sparsity_threshold: float = 0.5,
    ) -> pd.DataFrame:
        """
        Merge a study based on a similarity score until the sparsity threshold is reached.

        Parameters:
            - initial_study (MetabolightDataset): Initial study object to begin with.
            - initial_study_index (int): Index of the study for the merge.
            - metric (str): Similarity metric used while merging. (options: jaccard, weighted_jaccard, borish)
            - sparsity_threshold (float): Threshold for sparsity. The merging stops when
              the sparsity of the merged DataFrame exceeds this threshold. (default: 0.5)

        Returns:
            - pd.DataFrame: Merged DataFrame.
        """
        relation_df = initial_study.relation_df
        metric_df = relation_df.sort_values(by=metric, ascending=False)

        initial_study_df = initial_study.data.copy()
        merged_df = initial_study.data.copy()
        previous_merged_df = None

        # Calculate sparsity
        sparsity = nan_sparsity(merged_df)

        merged_study_names = [initial_study.study_name]  # Logging
        self.logger.info(f"STUDY MERGER: Started merging: {initial_study.study_name}")

        for index, _ in metric_df.iterrows():
            # Check index for merging: relation_df.index < study_index
            current_index = index if index < initial_study_index else index + 1

            merged_df = pd.concat(
                [merged_df, self.metabolight_dataset_list[current_index].data]
            )
            merged_study_names.append(
                self.metabolight_dataset_list[current_index].study_name
            )

            # Calculate sparsity
            sparsity = nan_sparsity(merged_df)

            if sparsity > sparsity_threshold:
                self.logger.info(
                    f"STUDY MERGER: Sparsity exceeded the threshold: {(sparsity * 100):.2f}%"
                )
                self.logger.info(
                    f"STUDY MERGER: Merged {len(merged_study_names)} studies: {merged_study_names}"
                )
                return (
                    previous_merged_df
                    if previous_merged_df is not None
                    else initial_study_df,
                    merged_study_names,
                )

            previous_merged_df = merged_df

        return merged_df, merged_study_names

    def merge_all_studies_until_sparsity_threshold(
        self,
        output_folder_path: str,
        logging_path: str,
        metric: str,
        sparsity_threshold: float = 0.5,
        save: bool = False,
    ) -> list:
        """Try to find an optimal merge subset for every study in given folder path."""
        if not os.path.exists(output_folder_path):
            os.makedirs(output_folder_path)

        if logging_path is not None:
            self.logger = setup_logger(
                log_fpath=os.path.join(WORKBENCH_DATA_PATH, logging_path)
            )

        # Store clustered study names for plotting
        self.clustered_studies = []

        self.logger.info(f"#################### STUDY MERGER ####################")
        self.logger.info(
            f"STUDY MERGER: Merging based on {metric.capitalize()} similarity with sparsity_threshold {sparsity_threshold * 100:.2f}%."
        )

        for study_index, initial_study in enumerate(self.metabolight_dataset_list):
            self.logger.info(f"######################################################")

            merged_df, merged_study_names = self._merge_study_until_sparsity_threshold(
                initial_study, study_index, metric, sparsity_threshold
            )
            # Hold for plotting a dendogram
            self.clustered_studies.append(merged_study_names)

            self.logger.info(
                f"STUDY MERGER: Merged study has shape: {merged_df.shape} --> {merged_df.shape[0]} patients and {merged_df.shape[1]} metabolites"
            )
            self.logger.info(
                f"STUDY MERGER: Merged study has {(nan_sparsity(merged_df) * 100):.2f}% sparsity."
            )
            self.logger.info(
                f"STUDY MERGER: Merged study has {self.calculate_metabolite_coverage(merged_df):.2f}% metabolite coverage."
            )

            if save:
                combined_study_name = "_".join(merged_study_names)

                save_path = os.path.join(
                    output_folder_path, f"{combined_study_name}_{metric}.csv"
                )

                merged_df.to_csv(save_path, index=False)
                self.logger.info(
                    f"STUDY MERGER: Merged DataFrame saved at: {save_path}"
                )
                self.logger.info(
                    f"######################################################"
                )

        self.logger.info(
            f"STUDY MERGER: There are {len(self.clustered_studies)} total models."
        )

        # Remove duplicate entries from clustered_studies list
        unique_clustered_studies = []
        for study in self.clustered_studies:
            study_tuple = tuple(sorted(study))
            if study_tuple not in unique_clustered_studies:
                unique_clustered_studies.append(study_tuple)

        self.clustered_studies = [
            list(study_tuple) for study_tuple in unique_clustered_studies
        ]

        self.logger.info(
            f"STUDY MERGER: There are {len(self.clustered_studies)} unique models."
        )

        return self.clustered_studies

    ################################# UTILITY #################################

    def __getitem__(self, index):
        # TODO fix it. Im not sure
        reel_index = index
        for metabolight_dataset in self.metabolight_dataset_list:
            if reel_index < len(metabolight_dataset):
                return metabolight_dataset.data[reel_index]
            else:
                reel_index -= len(metabolight_dataset)

    def __len__(self):
        return self.n_instances

    def calculate_metabolite_coverage(self, study_data: pd.DataFrame) -> float:
        """Calculate the metabolite coverage in a given study DataFrame."""
        unique_metabolites = set(self.unique_metabolite_names)
        metabolites_in_dataframe = set(study_data.columns)

        coverage = (
            len(metabolites_in_dataframe.intersection(unique_metabolites))
            / len(unique_metabolites)
            * 100
        )

        return coverage
