import io
import json
import os

import pandas as pd
import requests


class RefMetMapper:
    def __init__(
        self,
        database: str = None,
        study_path: str = None,
        verbose: bool = True,
    ) -> None:
        """
        Initialize a RefMetMapper object.

        Parameters:
        - database (str): The name of the database being used.
        - study_path (str): The path to the study data in CSV format.
        - verbose (bool): If True, print verbose output during processing.
        """
        if study_path:
            self.database = database
            self.study_id = self._extract_study_id(study_path)
            self.study_df = pd.read_csv(study_path)
            self.metabolite_names = list(self.study_df.columns)
            self.metabolite_names.remove("Factors")
            self.mapping_dict = {}
            self.mapping_path = self._set_mapping_path()
            self.verbose = verbose

            self._obtain_refmet_names()

        self.verbose = verbose

    @staticmethod
    def _extract_study_id(file_path: str) -> str:
        """
        Extract the study_id from the file path.
        """
        study_id = os.path.basename(file_path).split(".csv")[0]
        return study_id

    def _set_mapping_path(self) -> str:
        """
        Set the path for saving the mapping data.
        """
        mapping_directory = os.path.join(
            "datasets", "disease_datasets", self.database, "refmet-mapping"
        )
        if not os.path.exists(mapping_directory):
            os.makedirs(mapping_directory)

        return os.path.join(mapping_directory, f"{self.study_id}.json")

    def _obtain_refmet_names(self) -> None:
        """
        Obtain RefMet names for metabolites and create a mapping dictionary.
        """
        if self.verbose:
            print(f"######## STEP: RefMet names for study: {self.study_id} ########")

        if not os.path.exists(self.mapping_path):
            if self.database == "metabolomics_workbench":
                url = (
                    f"https://www.metabolomicsworkbench.org/rest/study/study_id/"
                    + self.study_id
                    + "/data"
                )
                try:
                    print(f"Requesting study: {self.study_id} for mapping.")
                    response = requests.get(url, timeout=60)
                    data = response.json()
                except requests.exceptions.Timeout:
                    print(
                        f"Timeout occurred for study {self.study_id}, skipping this study."
                    )
                # If the response is an empty list, skip this iteration
                if not data:
                    print(f"Skipped study {self.study_id}, empty study.")

                # Check if all keys have a dictionary value
                if all(
                    isinstance(value, dict) for value in data.values()
                ):  # Multiple metabolite items in response dictionary
                    for metabolite_data in data.values():
                        # Don't record unmapped metabolites
                        if metabolite_data["refmet_name"] != "":
                            metabolite_name = metabolite_data["metabolite_name"]
                            refmet_name = metabolite_data["refmet_name"]
                            self.mapping_dict[metabolite_name] = refmet_name

                else:  # Single metabolite data block in the response dictionary, weird
                    metabolite_name = data["metabolite_name"]
                    refmet_name = data["refmet_name"]
                    self.mapping_dict[metabolite_name] = refmet_name

            elif self.database == "metabolights":
                # Use R converted POST request API
                req_body = "\n".join(self.metabolite_names)

                # Set up the data for the RefMet request
                data = {"metabolite_name": req_body}

                # Run the RefMet request on the Metabolomics Workbench server
                url = "https://www.metabolomicsworkbench.org/databases/refmet/name_to_refmet_new_min.php"

                try:
                    print(f"Requesting metabolite mapping for study {self.study_id}")
                    req = requests.post(url, data=data)
                except requests.exceptions.Timeout:
                    print(
                        f"Timeout occurred for study {self.study_id}, skipping this study."
                    )

                # Decode response
                mapped_df = pd.read_csv(
                    io.StringIO(req.content.decode("utf-8")), sep="\t"
                )
                raw_metabolite_names = mapped_df["Input name"]
                refmet_names = mapped_df["Standardized name"]

                # Recording mapping JSON
                self.mapping_dict = dict(zip(raw_metabolite_names, refmet_names))
                self.mapping_dict = {
                    key: value
                    for key, value in self.mapping_dict.items()
                    if value != "-"
                }

            # Reporting mapping ratio
            total_metabolites = len(self.metabolite_names)
            mapped_metabolites = len(self.mapping_dict.keys())
            mapping_ratio = (mapped_metabolites / total_metabolites) * 100
            print(
                f"Succesfully mapped {mapped_metabolites} out of {total_metabolites} metabolites | Mapping ratio = {mapping_ratio:2f}%"
            )
        else:  # Mapping file exists
            if self.verbose:
                print(f"A mapping for study {self.study_id} already exists.")

            with open(self.mapping_path, "r") as json_file:
                self.mapping_dict = json.load(json_file)

            if self.verbose:
                print(f"Mapping file {self.mapping_path} has been loaded.")

    def save_mapping(self) -> None:
        """
        Save the mapping dictionary to a JSON file.
        """
        if not os.path.exists(self.mapping_path):
            with open(self.mapping_path, "w") as json_file:
                json.dump(self.mapping_dict, json_file, indent=2)

            if self.verbose:
                print(
                    f"Mapping JSON file for study has been saved to {self.mapping_path}"
                )

    def apply_mapping(self, output_directory: str) -> None:
        """
        Map metabolite names, take averages, and save the mapped data.

        Parameters:
        - output_directory (str): The directory where the mapped data will be saved.
        """
        print(
            f"###################### STEP: Mapping with RefMet names ######################"
        )
        if not os.path.exists(output_directory):
            os.makedirs(output_directory)

        for metabolite_name in self.metabolite_names:
            if metabolite_name in self.mapping_dict.keys():
                refmet_name = self.mapping_dict[metabolite_name]
                # Rename the column in the DataFrame
                self.study_df = self.study_df.rename(
                    columns={metabolite_name: refmet_name}
                )
            else:
                print(f"Dropping unmapped metabolite: {metabolite_name}")
                self.study_df.drop(columns=[metabolite_name], inplace=True)

        # Take average of repetetive named columns
        for column_name in self.study_df.columns.unique():
            # DEBUG : self.study_df[column_name].dtype.name != "object"
            if (
                len(self.study_df[column_name].shape) > 1
            ):  # Skip string column and single column metabolites
                temp_series = self.study_df[column_name].mean(axis=1)
                del self.study_df[column_name]
                self.study_df[column_name] = temp_series

        # Sort the columns alphabetically, excluding the "Factors" column
        columns_to_sort = self.study_df.columns.tolist()
        if "Factors" in columns_to_sort:
            columns_to_sort.remove("Factors")
        columns_to_sort.sort()

        # Add "Factors" column back at the beginning of the sorted list
        if "Factors" in self.study_df.columns:
            columns_to_sort.insert(0, "Factors")

        self.study_df = self.study_df[columns_to_sort]

        # Save the mapped DataFrame to a CSV file
        mapped_csv_path = os.path.join(output_directory, f"{self.study_id}.csv")
        self.study_df.to_csv(mapped_csv_path, index=False)

        print(f"Mapped data saved to: {mapped_csv_path}")

    def create_refmet_mapping(self, input_dir, output_dir) -> None:
        """
        Create refmet-mapping.json merging individual mapping files.
        Remove duplicate keys in the dictionary if occurs.
        """
        if self.verbose:
            print(
                f"###################### STEP: REFMET-MAPPING.JSON ######################"
            )

        if not os.path.isdir(input_dir):
            if self.verbose:
                print(f"Input path '{input_dir}' is not a directory.")
            return

        refmet_mapping = {}

        # Read mapping files in input directory
        for mapping_file in os.listdir(input_dir):
            if mapping_file.endswith(".json"):
                mapping_path = os.path.join(input_dir, mapping_file)

                with open(mapping_path, "r") as json_file:
                    data = json.load(json_file)
                    for key, value in data.items():
                        # Adding unique keys, metabolites only
                        if key not in refmet_mapping:
                            refmet_mapping[key] = value
                        else:
                            if self.verbose:
                                print(
                                    f"KEY: Duplicate key found: '{key}' in multiple files. Skipping."
                                )

        # Sort the dictionary by keys
        refmet_mapping = dict(sorted(refmet_mapping.items()))

        # Unique keys and values
        num_unique_keys = len(set(refmet_mapping.keys()))
        num_unique_values = len(set(refmet_mapping.values()))

        if self.verbose:
            print(f"LOG: Number of unique keys: {num_unique_keys}")
            print(f"LOG: Number of unique values: {num_unique_values}")

        output_path = os.path.join(output_dir, "refmet-mapping.json")
        with open(output_path, "w") as json_file:
            json.dump(refmet_mapping, json_file, indent=2)
            if self.verbose:
                print(f"OUTPUT: refmet-mapping.json has been created at {output_path}.")


if __name__ == "__main__":

    # EXAMPLE_STUDY_PATH = os.path.join(
    #     "datasets",
    #     "disease_datasets",
    #     "metabolomics_workbench",
    #     "02_merged_human_only",
    #     "ST002856.csv",
    # )

    # WORKBENCH_MAPPED_HUMAN_ONLY_DATA_PATH = os.path.join(
    #     "datasets", "disease_datasets", "metabolomics_workbench", "03_mapped_human_only"
    # )

    # mapper.save_mapping()
    # mapper.apply_mapping(output_directory=WORKBENCH_MAPPED_HUMAN_ONLY_DATA_PATH)

    # Utiliy example
    WORKBENCH_DIR = os.path.join(
        "datasets", "disease_datasets", "metabolomics_workbench"
    )

    WORKBENCH_REFMET_MAPPING_DIR = os.path.join(
        "datasets", "disease_datasets", "metabolomics_workbench", "refmet-mapping"
    )

    METABOLIGHTS_DIR = os.path.join("datasets", "disease_datasets", "metabolights")

    METABOLIGHTS_MAPPING_DIR = os.path.join(
        "datasets", "disease_datasets", "metabolights", "refmet-mapping"
    )

    mapper = RefMetMapper()
    mapper.create_refmet_mapping(
        input_dir=METABOLIGHTS_MAPPING_DIR, output_dir=METABOLIGHTS_DIR
    )
