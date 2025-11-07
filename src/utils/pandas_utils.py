import numpy as np
import pandas as pd


def nan_sparsity(dataframe: pd.DataFrame) -> float:
    """Calculate the sparsity of a pandas DataFrame."""
    sparsity = dataframe.isna().sum().sum() / (len(dataframe) * len(dataframe.columns))

    return sparsity


################################### Q ERROR ###################################


def Q_Error(y_pred: pd.DataFrame, y_true: pd.DataFrame) -> float:
    """Calculate the Q-Error between two pandas DataFrames."""
    assert y_pred.shape == y_true.shape, "DataFrames must have the same shape."

    y_pred_flat = y_pred.values.flatten()
    y_true_flat = y_true.values.flatten()

    q_error = np.mean(np.maximum(y_pred_flat / y_true_flat, y_true_flat / y_pred_flat))

    return q_error


def Q_Error_1D(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Calculate the Q-Error between two numpy ndarrays."""
    assert y_pred.shape == y_true.shape, "Arrays must have the same shape."

    q_error = np.mean(np.maximum(y_pred / y_true, y_true / y_pred))

    return q_error


def Sim_Q_Error(y_pred: pd.DataFrame, y_true: pd.DataFrame) -> float:
    assert y_pred.shape == y_true.shape, "DataFrames must have the same shape."

    y_pred_flat = y_pred.values.flatten()
    y_true_flat = y_true.values.flatten()

    y_pred_flat = y_pred_flat[y_pred_flat != 0]
    y_true_flat = y_true_flat[y_true_flat != 0]

    q_error = np.mean(np.maximum(y_pred_flat / y_true_flat, y_true_flat / y_pred_flat))

    return q_error


################################### MAE ###################################


def MAE(y_pred: pd.DataFrame, y_true: pd.DataFrame) -> float:
    """Calculate the Mean Absolute Error (MAE) between two pandas DataFrames."""
    assert y_pred.shape == y_true.shape, "DataFrames must have the same shape."

    y_pred_flat = y_pred.values.flatten()
    y_true_flat = y_true.values.flatten()

    # Calculate MAE
    mae = np.mean(np.abs(y_pred_flat - y_true_flat))

    return mae


def MAE_1D(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Calculate the Mean Absolute Error (MAE) between two numpy ndarrays."""
    assert y_pred.shape == y_true.shape, "DataFrames must have the same shape."

    return np.mean(np.abs(y_pred - y_true))


################################### MAPE ###################################


def Sim_MAPE(y_pred: pd.DataFrame, y_true: pd.DataFrame) -> float:
    """
    Calculate the Mean Absolute Percentage Error (MAPE) between two pandas DataFrames.
    """
    assert y_pred.shape == y_true.shape, "DataFrames must have the same shape."

    y_pred_flat = y_pred.values.flatten()
    y_true_flat = y_true.values.flatten()

    y_pred_flat = y_pred_flat[y_pred_flat != 0]
    y_true_flat = y_true_flat[y_true_flat != 0]

    assert y_pred_flat.shape == y_true_flat.shape

    # Avoid division by zero by replacing 0 in y_true with a very small value
    epsilon = 1e-8
    y_true_replaced = y_true.replace(0, epsilon)

    # Calculate MAPE
    mape = np.mean(np.abs((y_true - y_pred) / y_true_replaced))

    return mape


################################### MSE ###################################


def MSE(y_pred: pd.DataFrame, y_true: pd.DataFrame) -> float:
    """Calculate the Mean Squared Error (MSE) between two pandas DataFrames."""
    assert y_pred.shape == y_true.shape, "DataFrames must have the same shape."

    y_pred_flat = y_pred.values.flatten()
    y_true_flat = y_true.values.flatten()

    mse = np.mean((y_pred_flat - y_true_flat) ** 2)

    return mse


def MSE_1D(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Calculate the Mean Squared Error (MSE) between two numpy ndarrays."""
    assert y_pred.shape == y_true.shape, "Arrays must have the same shape."

    return np.mean((y_pred - y_true) ** 2)


################################### RMSE ###################################


def RMSE(y_pred: pd.DataFrame, y_true: pd.DataFrame) -> float:
    """Calculate the Root Mean Squared Error (RMSE) between two pandas DataFrames."""
    assert y_pred.shape == y_true.shape, "DataFrames must have the same shape."

    y_pred_flat = y_pred.values.flatten()
    y_true_flat = y_true.values.flatten()

    rmse = np.sqrt(np.mean((y_pred_flat - y_true_flat) ** 2))

    return rmse


def RMSE_1D(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Calculate the Root Mean Squared Error (RMSE) between two numpy ndarrays."""
    assert y_pred.shape == y_true.shape, "Arrays must have the same shape."

    return np.sqrt(np.mean((y_pred - y_true) ** 2))


################################### NRMSE ###################################


def NRMSE(y_pred: pd.DataFrame, y_true: pd.DataFrame) -> float:
    """
    Calculate the Normalized Root Mean Squared Error (NMRSE) between two pandas DataFrames.

    Parameters:
        y_pred (pandas.DataFrame): First DataFrame.
        y_true (pandas.DataFrame): Second DataFrame.

    Returns:
        float: NMRSE value.
    """
    assert y_pred.shape == y_true.shape, "DataFrames must have the same shape."

    y_pred_flat = y_pred.values.flatten()
    y_true_flat = y_true.values.flatten()

    rmse = np.sqrt(np.mean((y_pred_flat - y_true_flat) ** 2))

    # Calculate the range of the target variable
    target_range = y_true.values.max() - y_true.values.min()

    # Calculate NMRSE
    nmrse = rmse / target_range

    return nmrse


def Sim_NRMSE(y_pred: pd.DataFrame, y_true: pd.DataFrame, mode: str) -> float:
    """
    Calculate the Normalized Root Mean Squared Error (NMRSE) between two pandas DataFrames.

    Parameters:
        y_pred (pandas.DataFrame): First DataFrame.
        y_true (pandas.DataFrame): Second DataFrame.
        mode (str): Normalization mode. Options: "mean", "std", "range", "iqr".

    Returns:
        float: NMRSE value.
    """
    assert y_pred.shape == y_true.shape, "DataFrames must have the same shape."

    y_pred_flat = y_pred.values.flatten()  # np.ndarray
    y_true_flat = y_true.values.flatten()

    # Find indices of zero values in y_pred_flat
    zero_indices = np.where(y_pred_flat == 0)[0]

    y_pred_flat = y_pred_flat[y_pred_flat != 0]
    y_true_flat = np.delete(y_true_flat, zero_indices)

    assert y_pred_flat.shape == y_true_flat.shape

    rmse = np.sqrt(np.mean((y_pred_flat - y_true_flat) ** 2))

    if mode == "mean":
        target_range = np.mean(y_true_flat)
    elif mode == "std":
        target_range = np.std(y_true_flat)
    elif mode == "range":
        target_range = y_true_flat.max() - y_true_flat.min()
    elif mode == "iqr":
        Q1 = np.percentile(y_true_flat, 25)
        Q3 = np.percentile(y_true_flat, 75)
        target_range = Q3 - Q1
    else:
        raise ValueError(
            "Invalid mode. Supported modes are 'mean', 'std', 'range', 'iqr'."
        )

    # Calculate NMRSE
    nmrse = rmse / target_range

    return nmrse


################################### R2 ###################################


def R2(y_pred: pd.DataFrame, y_true: pd.DataFrame) -> float:
    """Calculate the R-squared (coefficient of determination) between two pandas DataFrames."""
    assert y_pred.shape == y_true.shape, "DataFrames must have the same shape."

    y_pred_flat = y_pred.values.flatten()
    y_true_flat = y_true.values.flatten()

    mean_true = np.mean(y_true_flat)

    rss = np.sum((y_true_flat - y_pred_flat) ** 2)  # residual sum of squares (RSS)
    tss = np.sum((y_true_flat - mean_true) ** 2)  # total sum of squares (TSS)

    r2 = 1 - (rss / tss)

    return r2


def R2_1D(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Calculate the R-squared (coefficient of determination) between two numpy ndarrays."""
    assert y_pred.shape == y_true.shape, "Arrays must have the same shape."

    mean_true = np.mean(y_true)

    rss = np.sum((y_true - y_pred) ** 2)  # residual sum of squares (RSS)
    tss = np.sum((y_true - mean_true) ** 2)  # total sum of squares (TSS)

    r2 = 1 - (rss / tss)

    return r2


################################### JACCARD SIMILARITY ###################################


def weighted_jaccard_sim(dataset_1: pd.DataFrame, dataset_2: pd.DataFrame) -> float:
    """Calculate weighted Jaccard similarity based on Ali Hoca's proposal."""
    dataset_1_features = set(dataset_1.columns)
    dataset_2_features = set(dataset_2.columns)

    intersecting_features = dataset_1_features.intersection(dataset_2_features)
    union_size = len(dataset_1_features.union(dataset_2_features))

    # If there are no intersecting features, similarity is 0
    if not intersecting_features:
        return 0.0

    total_contribution = 0.0

    for feature in intersecting_features:
        min_1, max_1 = dataset_1[feature].min(), dataset_1[feature].max()
        min_2, max_2 = dataset_2[feature].min(), dataset_2[feature].max()

        # Weighted contribution
        sum_abs_diff = abs(min_1 - min_2) + abs(max_1 - max_2)
        denom = max(max_1, max_2) - min(min_1, min_2)

        if sum_abs_diff == 0:
            contribution = 1.0
        else:
            contribution = 1 - (sum_abs_diff / denom)

        total_contribution += contribution

    weighted_jaccard = total_contribution / union_size if union_size != 0 else 0

    return weighted_jaccard
