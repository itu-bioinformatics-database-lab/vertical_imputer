from src.data_pipeline.metabolights_data_pipeline import MetaboLightsDataPipeline
from src.utils.constants import *

if __name__ == "__main__":

    ftp_url = "ftp.ebi.ac.uk"

    pipeline = MetaboLightsDataPipeline(verbose=True)

    # UTILITY
    # pipeline.log_empty_percentages(
    #     input_folder_path=METABOLIGHTS_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH,
    #     log_folder_path=METABOLIGHTS_DATA_PATH,
    # )
    # pipeline.box_plot_empty_percentage(
    #     input_folder_path=METABOLIGHTS_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH,
    #     mode="save",
    #     save_folder=os.path.join(PLOTS_PATH),
    # )
    # pipeline._get_unique_patient_metabolite_count(
    #     input_folder_path=WORKBENCH_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH
    # )

    # MAIN PIPELINE
    # pipeline._download_tsv_files(
    #     ftp_url=ftp_url, destination_folder=METABOLIGHTS_RAW_DATA_PATH
    # )
    # pipeline._extract_metadata(
    #     input_path=METABOLIGHTS_RAW_DATA_PATH,
    #     output_path=METABOLIGHTS_DATA_PATH,
    #     verbose=True,
    # )
    # pipeline._seperate_homosapiens(
    #     metadata_path=METABOLIGHTS_METADATA_PATH,
    #     input_path=METABOLIGHTS_RAW_DATA_PATH,
    #     output_path=METABOLIGHTS_RAW_HUMAN_ONLY_DATA_PATH,
    #     verbose=True,
    # )
    # pipeline._parser(
    #     input_path=METABOLIGHTS_RAW_HUMAN_ONLY_DATA_PATH,
    #     output_path=METABOLIGHTS_PARSED_HUMAN_ONLY_DATA_PATH,
    #     verbose=True,
    # )
    # pipeline._filter_folders(
    #     input_path=METABOLIGHTS_PARSED_HUMAN_ONLY_DATA_PATH,
    #     output_path=METABOLIGHTS_FILTERED_HUMAN_ONLY_DATA_PATH,
    #     metabolite_drop_count=50,
    #     verbose=True,
    # )
    # pipeline._create_study_csv(
    #     input_path=METABOLIGHTS_FILTERED_HUMAN_ONLY_DATA_PATH,
    #     output_path=METABOLIGHTS_MERGED_HUMAN_ONLY_DATA_PATH,
    #     verbose=True,
    # )
    # pipeline._apply_mapping(
    #     mapping_name="refmet",
    #     mode="files",
    #     input_path=METABOLIGHTS_MERGED_HUMAN_ONLY_DATA_PATH,
    #     output_path=METABOLIGHTS_MAPPED_HUMAN_ONLY_DATA_PATH,
    # )
    # pipeline._filter_patients(
    #     input_path=METABOLIGHTS_MAPPED_HUMAN_ONLY_DATA_PATH,
    #     output_path=METABOLIGHTS_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH,
    #     metabolite_drop_count=50,
    #     verbose=True,
    # )
    # pipeline._fill_missing(
    #     mode="files",
    #     imputer_type="knn",
    #     input_path=METABOLIGHTS_FILTERED_STUDY_HUMAN_ONLY_DATA_PATH,
    #     output_path=METABOLIGHTS_RANDOM_FILLED_HUMAN_ONLY_DATA_PATH,
    # )
    # pipeline._normalize(
    #     mode="files",
    #     input_path=METABOLIGHTS_RANDOM_FILLED_HUMAN_ONLY_DATA_PATH,
    #     output_path=METABOLIGHTS_NORMALIZED_HUMAN_ONLY_DATA_PATH,
    #     verbose=True,
    # )
    # pipeline._create_metabolights_csv(
    #     input_path=METABOLIGHTS_RANDOM_FILLED_HUMAN_ONLY_DATA_PATH,
    #     output_path=METABOLIGHTS_DATA_PATH,
    # )
    # pipeline._filter_metabolights_csv(
    #     input_path=METABOLIGHTS_REFMET_CSV_PATH,
    #     output_path=METABOLIGHTS_REFMET_FILTERED_CSV_PATH,
    #     metabolite_drop_count=50,
    #     patient_drop_count=50,
    # )
