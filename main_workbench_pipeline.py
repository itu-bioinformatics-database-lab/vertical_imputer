from src.data_pipeline.workbench_data_pipeline import WorkbenchDataPipeline
from src.utils.constants import *

if __name__ == "__main__":

    pipeline = WorkbenchDataPipeline(verbose=True)

    # UTILITY
    # pipeline.log_empty_percentages(
    #     input_folder_path=WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH,
    #     log_folder_path=WORKBENCH_DATA_PATH,
    # )
    # pipeline.box_plot_empty_percentage(
    #     input_folder_path=WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH,
    #     mode="save",
    #     save_folder=os.path.join(PLOTS_PATH),
    # )
    # pipeline._extract_human_metadata(
    #     output_path=os.path.join(WORKBENCH_DATA_PATH, "workbench_human_metdata.json")
    # )
    # pipeline._get_unique_patient_metabolite_count(
    #     input_folder_path=WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH
    # )

    # RAW FILES
    # pipeline._download_raw_homo_sapiens(
    #     destination_path=WORKBENCH_RAW_HUMAN_ONLY_DATA_PATH
    # )

    # MAIN PIPELINE
    # pipeline._download_parsed_homo_sapiens(
    #     destination_path=WORKBENCH_PARSED_HUMAN_ONLY_DATA_PATH
    # )
    # pipeline._filter_studies(
    #     input_path=WORKBENCH_PARSED_HUMAN_ONLY_DATA_PATH,
    #     output_path=WORKBENCH_FILTERED_HUMAN_ONLY_DATA_PATH,
    #     metabolite_drop_count=50,
    # )
    # pipeline._merge_analyses(
    #     input_path=WORKBENCH_FILTERED_HUMAN_ONLY_DATA_PATH,
    #     output_path=WORKBENCH_MERGED_HUMAN_ONLY_DATA_PATH,
    # )
    # pipeline._apply_mapping(
    #     mapping_name="refmet",
    #     mode="files",
    #     input_path=WORKBENCH_MERGED_HUMAN_ONLY_DATA_PATH,
    #     output_path=WORKBENCH_MAPPED_HUMAN_ONLY_DATA_PATH,
    # )
    # pipeline._filter_patients(
    #     input_path=WORKBENCH_MAPPED_HUMAN_ONLY_DATA_PATH,
    #     output_path=WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH,
    #     metabolite_drop_count=50,
    # )
    # pipeline._fill_missing(
    #     mode="files",
    #     imputer_type="knn",
    #     input_path=WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH,
    #     output_path=WORKBENCH_RANDOM_FILLED_HUMAN_ONLY_DATA_PATH,
    # )
    # pipeline._normalize(
    #     mode="files",
    #     input_path=WORKBENCH_RANDOM_FILLED_HUMAN_ONLY_DATA_PATH,
    #     output_path=WORKBENCH_NORMALIZED_HUMAN_ONLY_DATA_PATH,
    # )
    # pipeline._create_workbench_csv(
    #     input_path=WORKBENCH_RANDOM_FILLED_HUMAN_ONLY_DATA_PATH,
    #     output_path=WORKBENCH_DATA_PATH,
    # )
    # pipeline._filter_workbench_csv(
    #     input_path=WORKBENCH_REFMET_CSV_PATH,
    #     output_path=WORKBENCH_REFMET_FILTERED_CSV_PATH,
    #     metabolite_drop_count=50,
    #     patient_drop_count=50,
    # )
