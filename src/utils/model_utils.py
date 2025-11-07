import os
import shutil


def delete_duplicate_models(dir_path: str) -> None:
    """Deletes duplicate models created from the k-folds from models_directory."""

    model_files = os.listdir(dir_path)
    seen_models = {}

    for file in model_files:
        if file.endswith(".pt"):
            base_name = "_".join(file.split("_")[:-1])

            # If this is the first time we're seeing this model, or if it ends with cv0.pt, keep it
            if base_name not in seen_models or file.endswith("cv0.pt"):
                # If we've already seen this model and it doesn't end with cv0.pt, delete the previous one
                if base_name in seen_models and not seen_models[base_name].endswith(
                    "cv0.pt"
                ):
                    delete_path = os.path.join(dir_path, seen_models[base_name])
                    os.remove(delete_path)
                    print(f"Deleting model in path: {delete_path}")

                # Update the seen_models dictionary with the current file
                seen_models[base_name] = file
            else:
                delete_path = os.path.join(dir_path, file)
                os.remove(delete_path)
                print(f"Deleting model in path: {delete_path}")


def move_duplicate_models(dir_path: str, backup_dir: str) -> None:
    """
    Moves duplicate models created from the k-folds from models_directory to a backup directory.
    """
    # Ensure the backup directory exists
    os.makedirs(backup_dir, exist_ok=True)

    model_files = os.listdir(dir_path)
    seen_models = {}

    for file in model_files:
        if file.endswith(".pt"):
            base_name = "_".join(file.split("_")[:-1])

            # If this is the first time we're seeing this model, or if it ends with cv0.pt, keep it
            if base_name not in seen_models or file.endswith("cv0.pt"):
                # If we've already seen this model and it doesn't end with cv0.pt, move the previous one
                if base_name in seen_models and not seen_models[base_name].endswith(
                    "cv0.pt"
                ):
                    move_path = os.path.join(dir_path, seen_models[base_name])
                    backup_path = os.path.join(backup_dir, seen_models[base_name])
                    shutil.move(move_path, backup_path)
                    print(f"Moving model from {move_path} to {backup_path}")

                # Update the seen_models dictionary with the current file
                seen_models[base_name] = file
            else:
                move_path = os.path.join(dir_path, file)
                backup_path = os.path.join(backup_dir, file)
                shutil.move(move_path, backup_path)
                print(f"Moving model from {move_path} to {backup_path}")


def rename_models(dir_path: str) -> None:
    """Rename the models for approach 2"""
    model_files = os.listdir(dir_path)

    for file in model_files:
        if file.endswith("__cv0.pt"):
            new_file_name = file.replace("__cv0.pt", ".pt")

            old_file_path = os.path.join(dir_path, file)
            new_file_path = os.path.join(dir_path, new_file_name)

            os.rename(old_file_path, new_file_path)
            print(f"Renaming {old_file_path} as {new_file_path}")
