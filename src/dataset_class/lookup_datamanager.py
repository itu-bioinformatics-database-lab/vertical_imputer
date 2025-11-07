import os

from src.dataset_class.dataset_manager import DatasetManager
from src.dataset_class.metabolight_dataset import MetabolightDataset
from src.dataset_class.multiple_dataset_manager import MultipleDatasetManager
from src.utils.constants import (
    WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH,
    WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_SAMPLE_DATA_PATH,
)


class LookupDataManager:
    def __init__(
        self,
        fill_na_mode: str,
        min_missing_th: float,
        max_missing_th: float,
        normalization_mode: str,
        folder_name: str = WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_SAMPLE_DATA_PATH,
        k_fold: int = 5,
        seed: int = 1773,
        verbose: bool = True,
    ) -> None:
        self.fill_na_mode = fill_na_mode
        self.min_missing_th = min_missing_th
        self.max_missing_th = max_missing_th
        self.normalization_mode = normalization_mode

        self.folder_name = folder_name
        self.k_fold = k_fold
        self.seed = seed
        self.verbose = verbose

        self.init_datamanager()

    def init_datamanager(self):
        """
        Initializes the data manager by loading datasets from the specified folder.
        """
        selected_fname_list = os.listdir(self.folder_name)
        # TODO: None olan seyler var dataset arasi assertion onemli sanki veya en basta filtrelemek gerekebilir
        datamanager_list = []
        self.datamanager_dict = {}

        total_patients, total_metabolites, total_cells = 0, 0, 0

        print(f"LOOKUP DATAMANAGER: Initializing datasets in the memory.")

        for ds_fname in selected_fname_list:
            print(f"------------------- STUDY: {ds_fname} -------------------")
            try:
                ds_path = os.path.join(self.folder_name, ds_fname)
                metabolight_dataset = MetabolightDataset(
                    file_path=ds_path,
                    fill_na_mode=self.fill_na_mode,
                    train_test_split=False,
                    simulate_missing=True,
                    fill_value=0,
                    min_missing_th=self.min_missing_th,
                    max_missing_th=self.max_missing_th,
                    batch_size=16,
                    vae_multiplier=16,
                    seed=self.seed,
                    verbose=self.verbose,
                )

                total_patients += metabolight_dataset.n_instances
                total_metabolites += metabolight_dataset.n_features

                data_manager = DatasetManager(
                    metabolight_dataset,
                    normalization_mode=self.normalization_mode,
                    k_folds=self.k_fold,
                    seed=self.seed,
                )
                datamanager_list.append(data_manager)
                self.datamanager_dict[data_manager.study_name] = data_manager
            except Exception as e:
                print(f"ERROR: {ds_fname}")
                print(f"Exception: {e}")

        total_cells = total_patients * total_metabolites

        print(f"LOOKUP DATAMANAGER: There are {total_patients} patients.")
        print(f"LOOKUP DATAMANAGER: There are {total_metabolites} metabolites.")
        print(f"LOOKUP DATAMANAGER: There are {total_cells} cells.")

        self.multiple_datamanager = MultipleDatasetManager(
            datamanager_list=datamanager_list,
            merge_value_type=None,
            k_folds=self.k_fold,
            seed=self.seed,
        )

        print(f"LOOKUP DATAMANAGER: Initialization has completed.")
        print(f"---------------------------------------------------------")
