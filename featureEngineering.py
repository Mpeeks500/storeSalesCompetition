import numpy as np
import pandas as pd
import os

from initialDataOverview import load_train_data


def add_family_group_bins(original_df, family_column="family"):
    """Append one-hot columns for the product-family groups."""
    FAMILY_GROUPS = {
        "FOOD1": {
            "BREAD/BAKERY", "BEVERAGES", "CLEANING", "DAIRY", "MEATS", "DELI",
            "EGGS", "GROCERY I", "FROZEN FOODS", "POULTRY", "PREPARED FOODS",
        },
        "HOMEGOODS": {
            "PERSONAL CARE", "HOME AND KITCHEN I", "HOME AND KITCHEN II", "HOME CARE",
            "HOME APPLIANCES", "SCHOOL AND OFFICE SUPPLIES", "CELEBRATION",
        },
        "FOOD2": {
            "GROCERY II", "LIQUOR,WINE,BEER", "SEAFOOD", "PRODUCE",
        },
        "HOBBY": {
            "AUTOMOTIVE", "LINGERIE", "BEAUTY", "PLAYERS AND ELECTRONICS",
            "LAWN AND GARDEN", "HARDWARE", "PET SUPPLIES", "MAGAZINES", "LADIESWEAR",
            "BABY CARE", "BOOKS",
        },
    }

    if family_column not in original_df.columns:
        raise KeyError(f"Feature column {family_column!r} must exist in original_df")

    result = original_df.copy()
    for group_name, family_names in FAMILY_GROUPS.items():
        result[f"{family_column}_bin_{group_name}"] = (
            original_df[family_column].isin(family_names)
        ).astype(int)
    return result




def add_percentage_bins(original_df, statistics_df, statistics_column, bin_edges, feature_column):
    """Append one-hot percentage-bin columns and return a copy of original_df.

    ``statistics_df`` maps values of ``feature_column`` to percentages in
    ``statistics_column``. ``bin_edges`` defines internal bin boundaries;
    boundaries at 0 and 1 are added automatically. Bins are
    left-inclusive/right-exclusive, except that the final bin includes 1.
    """
    # The feature to bin must exist in the dataframe being returned and transformed.
    if feature_column not in original_df.columns:
        raise KeyError(f"Feature column {feature_column!r} must exist in original_df")
    if statistics_column not in statistics_df.columns:
        raise KeyError(f"Column {statistics_column!r} must exist in statistics_df")

    provided_edges = np.asarray(bin_edges, dtype=float)
    if provided_edges.ndim != 1 or len(provided_edges) == 0:
        raise ValueError("bin_edges must be a non-empty one-dimensional list")

    edges = np.unique(np.concatenate(([0.0], provided_edges, [1.0])))
    if not np.all(np.diff(edges) > 0):
        raise ValueError("bin_edges must contain strictly increasing values between 0 and 1")
    if np.any((edges < 0) | (edges > 1)):
        raise ValueError("bin_edges must contain values between 0 and 1")

    # The first statistics_df column contains the feature values, while
    # feature_column is the name of the corresponding column in original_df.
    if statistics_df.shape[1] == 0:
        raise ValueError("statistics_df must contain at least one column")
    statistics_feature_column = statistics_df.columns[0]

    # Use the last statistic if a feature value occurs multiple times.
    lookup = statistics_df.drop_duplicates(statistics_feature_column, keep="last").set_index(statistics_feature_column)[statistics_column]
    percentages = pd.to_numeric(original_df[feature_column].map(lookup), errors="coerce").to_numpy()
    valid = np.isfinite(percentages) & (percentages >= 0) & (percentages <= 1)
    bin_indices = np.searchsorted(edges, percentages, side="right") - 1
    bin_indices[percentages == 1] = len(edges) - 2

    result = original_df.copy()
    for i, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        result[f"{feature_column}_{statistics_column}_bin_{start:g}_{end:g}"] = (valid & (bin_indices == i)).astype(int)

    return result



def check_one_hot_encoding(dataframe, feature_column):
    """Return whether each feature value has one consistent one-hot bin vector."""
    if feature_column not in dataframe.columns:
        raise KeyError(f"Feature column {feature_column!r} not found")

    bin_prefix = f"{feature_column}_"
    bin_columns = [
        column for column in dataframe.columns
        if isinstance(column, str) and column.startswith(bin_prefix) and "_bin_" in column
    ]
    if not bin_columns:
        raise ValueError(f"No bin columns found for feature {feature_column!r}")

    encoded = dataframe[bin_columns]
    if not encoded.isin([0, 1]).all().all():
        return False
    if not encoded.sum(axis=1).eq(1).all():
        return False

    # dropna=False also checks that rows with a missing feature value agree.
    for _, group in dataframe.groupby(feature_column, dropna=False, sort=False):
        if len(group[bin_columns].drop_duplicates()) != 1:
            return False
    return True


def find_one_hot_encoding_inconsistency(dataframe, feature_column):
    """Return a description of the first one-hot inconsistency found, or None."""
    if feature_column not in dataframe.columns:
        return f"Feature column {feature_column!r} does not exist"

    bin_prefix = f"{feature_column}_"
    bin_columns = [
        column for column in dataframe.columns
        if isinstance(column, str) and column.startswith(bin_prefix) and "_bin_" in column
    ]
    if not bin_columns:
        return f"No columns were found for feature {feature_column!r}"

    encoded = dataframe[bin_columns]
    bad_values = encoded.dropna().apply(
        lambda column: ~column.isin([0, 1])
    ).sum().sum()
    if bad_values:
        return f"{bad_values} cell(s) contain values other than 0 or 1"

    bad_row_count = (~encoded.sum(axis=1).eq(1)).sum()
    if bad_row_count:
        return f"{bad_row_count} row(s) do not have exactly one bin set to 1"

    inconsistent_values = []
    for value, group in dataframe.groupby(feature_column, dropna=False, sort=False):
        if len(group[bin_columns].drop_duplicates()) != 1:
            inconsistent_values.append(repr(value))

    if inconsistent_values:
        return (
            "The bin vector changes for one or more feature values: "
            + ", ".join(inconsistent_values[:10])
        )

    return None


def add_daily_transaction_percentage(original_df, date_column="date", transaction_column="sales"):
    """Append each row's share of the day's total transactions."""
    if date_column not in original_df.columns:
        raise KeyError(f"Feature column {date_column!r} must exist in original_df")
    if transaction_column not in original_df.columns:
        raise KeyError(f"Feature column {transaction_column!r} must exist in original_df")

    result = original_df.copy()
    transaction_counts = pd.to_numeric(result[transaction_column], errors="coerce")
    daily_totals = transaction_counts.groupby(result[date_column], dropna=False).transform("sum")

    result[f"{transaction_column}_daily_percentage"] = (
        transaction_counts.div(daily_totals.replace(0, np.nan)).fillna(0)
    )
    return result


def add_season_one_hot_features(original_df, date_column="date"):
    """Append one-hot season features derived from each row's date.

    Seasons follow the meteorological calendar: winter (December–February),
    spring (March–May), summer (June–August), and fall (September–November).
    Unparseable or missing dates receive zero for every season.
    """
    if date_column not in original_df.columns:
        raise KeyError(f"Feature column {date_column!r} must exist in original_df")

    dates = pd.to_datetime(original_df[date_column], errors="coerce")
    months = dates.dt.month
    result = original_df.copy()
    result["season_winter"] = months.isin([12, 1, 2]).astype(int)
    result["season_spring"] = months.isin([3, 4, 5]).astype(int)
    result["season_summer"] = months.isin([6, 7, 8]).astype(int)
    result["season_fall"] = months.isin([9, 10, 11]).astype(int)
    return result


def add_month_one_hot_features(original_df, date_column="date"):
    """Append one-hot month features derived from each row's date.

    Unparseable or missing dates receive zero for every month.
    """
    if date_column not in original_df.columns:
        raise KeyError(f"Feature column {date_column!r} must exist in original_df")

    months = pd.to_datetime(original_df[date_column], errors="coerce").dt.month
    month_names = (
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    )
    result = original_df.copy()
    for month_number, month_name in enumerate(month_names, start=1):
        result[f"month_{month_name}"] = months.eq(month_number).astype(int)
    return result


def add_years_from_beginning(original_df, date_column="date"):
    """Append years elapsed since 2013, based on each row's date."""
    if date_column not in original_df.columns:
        raise KeyError(f"Feature column {date_column!r} must exist in original_df")

    dates = pd.to_datetime(original_df[date_column], errors="coerce")
    result = original_df.copy()
    result["years_from_beginning"] = dates.dt.year - 2013
    return result


def add_store_location_features(original_df, stores_file="originalData/stores.csv"):
    """Append one-hot features for a store's city, state, type, and cluster.

    ``stores_file`` can be the path to stores.csv or a DataFrame containing
    ``store_nbr``, ``city``, ``state``, ``type``, and ``cluster``.
    """
    if "store_nbr" not in original_df.columns:
        raise KeyError("Feature column 'store_nbr' must exist in original_df")

    stores = pd.read_csv(stores_file) if isinstance(stores_file, (str, os.PathLike)) else stores_file
    if not isinstance(stores, pd.DataFrame):
        raise TypeError("stores_file must be a CSV path or pandas DataFrame")

    required_columns = {"store_nbr", "city", "state", "type", "cluster"}
    missing_columns = required_columns.difference(stores.columns)
    if missing_columns:
        raise KeyError(
            "stores data must contain columns: " + ", ".join(sorted(missing_columns))
        )
    if stores["store_nbr"].duplicated().any():
        raise ValueError("stores data must contain at unique store_nbr values")

    store_features = pd.get_dummies(
        stores[["store_nbr", "city", "state", "type", "cluster"]],
        columns=["city", "state", "type", "cluster"],
        prefix=["city", "state", "type", "cluster"],
        dtype=int,
    )

    result = original_df.copy()
    row_numbers = np.arange(len(result))
    merged = pd.DataFrame({"__row_number__": row_numbers, "store_nbr": result["store_nbr"]}).merge(
        store_features,
        on="store_nbr",
        how="left",
    ).sort_values("__row_number__")

    for column in store_features.columns:
        if column != "store_nbr":
            result[column] = merged[column].fillna(0).to_numpy(dtype=int)
    return result


if __name__ == "__main__":
    add_store_location_features(load_train_data()).to_csv("trainWithStoreLocationFeatures.csv", index=False)