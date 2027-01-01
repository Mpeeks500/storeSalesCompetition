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



def check_one_hot_encoding(filename, feature_column):
    """Return whether columns with the supplied prefix form consistent one-hot vectors.

    ``feature_column`` is used as a literal prefix or suffix; an optional trailing
    separator is therefore not required. If a matching source feature column exists,
    each of its values must also map to the same one-hot vector.
    """
    dataframe = pd.read_csv(filename)

    bin_prefix = feature_column
    bin_columns = [
        column for column in dataframe.columns
        if isinstance(column, str)
        and (column.startswith(bin_prefix) or column.endswith(bin_prefix))
        and column != feature_column
    ]
    if not bin_columns:
        raise ValueError(f"No bin columns found for prefix {feature_column!r}")

    encoded = dataframe[bin_columns]
    if not encoded.isin([0, 1]).all().all():
        return False
    if not encoded.sum(axis=1).eq(1).all():
        return False

    source_column = feature_column.rstrip("_")
    if source_column in dataframe.columns:
        # dropna=False also checks that rows with a missing source value agree.
        for _, group in dataframe.groupby(source_column, dropna=False, sort=False):
            if len(group[bin_columns].drop_duplicates()) != 1:
                return False
                
    return True



def find_one_hot_encoding_inconsistency(dataframe, feature_column):
    """Return/print one-hot inconsistencies for one name or multiple names.

    ``feature_column`` may be a feature name or a list/tuple of names.  Each
    name is treated as a prefix or suffix.  For a collection, a status message
    is printed for every name.  The return value is a dictionary mapping each
    name to its inconsistency description (or ``None``); passing a single name
    retains the original string/``None`` return behavior.
    """
    def find_for_feature(name):
        bin_prefix = f"{name}_"
        bin_columns = [
            column for column in dataframe.columns
            if isinstance(column, str)
            and (
                (column.startswith(bin_prefix) and "_bin_" in column)
                or column.startswith(name)
                or column.endswith(name)
            )
            and column != name
        ]
        if not bin_columns:
            if name not in dataframe.columns:
                return f"Feature column {name!r} does not exist"
            return f"No columns were found for feature {name!r}"

        encoded = dataframe[bin_columns]
        bad_values = encoded.dropna().apply(
            lambda column: ~column.isin([0, 1])
        ).sum().sum()
        if bad_values:
            return f"{bad_values} cell(s) contain values other than 0 or 1"

        bad_row_count = (~encoded.sum(axis=1).eq(1)).sum()
        if bad_row_count:
            return f"{bad_row_count} row(s) do not have exactly one bin set to 1"

        source_column = name.rstrip("_")
        if source_column not in dataframe.columns:
            if name.lower() == "cutoff" and "family" in dataframe.columns:
                source_column = "family"

        inconsistent_values = []
        if source_column in dataframe.columns:
            for value, group in dataframe.groupby(source_column, dropna=False, sort=False):
                if len(group[bin_columns].drop_duplicates()) != 1:
                    inconsistent_values.append(repr(value))

        if inconsistent_values:
            return (
                "The bin vector changes for one or more feature values: "
                + ", ".join(inconsistent_values[:10])
            )

        return None

    if isinstance(feature_column, (list, tuple, set)):
        results = {}
        for name in feature_column:
            if not isinstance(name, str):
                raise TypeError("Every feature name in feature_column must be a string")
            inconsistency = find_for_feature(name)
            results[name] = inconsistency
            if inconsistency is None:
                print(f"One-hot encoding for {name!r} is consistent")
            else:
                print(f"One-hot encoding for {name!r} is inconsistent: {inconsistency}")
        return results

    if not isinstance(feature_column, str):
        raise TypeError("feature_column must be a string or a list/tuple/set of strings")
    return find_for_feature(feature_column)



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


def add_family_sales_cutoff_features(
    original_df = load_train_data(),
    cutoffs_file = "onpromotionStatistics/onpromotionCutoffs.csv",
    family_column="family",
    sales_column="sales",
):
    """Append one-hot columns indicating sales above the cutoff for each family.

    ``cutoffs_file`` can be a CSV path or DataFrame with family names and cutoff
    values. The cutoff table must contain ``family`` and ``cutoff`` columns.
    Each resulting column is named ``<family>_above_onpromotion_cutoff``.
    """
    if family_column not in original_df.columns:
        raise KeyError(f"Feature column {family_column!r} must exist in original_df")
    if sales_column not in original_df.columns:
        raise KeyError(f"Feature column {sales_column!r} must exist in original_df")

    cutoffs = pd.read_csv(cutoffs_file) if isinstance(cutoffs_file, (str, os.PathLike)) else cutoffs_file
    if not isinstance(cutoffs, pd.DataFrame):
        raise TypeError("cutoffs_file must be a CSV path or pandas DataFrame")
    if family_column not in cutoffs.columns:
        raise KeyError(f"Cutoffs data must contain column {family_column!r}")

    cutoff_column = "cutoff" if "cutoff" in cutoffs.columns else None
    if cutoff_column is None:
        for candidate in ("sales_cutoff", "threshold", "cutoff_value"):
            if candidate in cutoffs.columns:
                cutoff_column = candidate
                break
    if cutoff_column is None:
        raise KeyError("Cutoffs data must contain a cutoff column")

    cutoffs = cutoffs[[family_column, cutoff_column]].copy()
    if cutoffs[family_column].duplicated().any():
        raise ValueError(f"Cutoffs data must contain unique {family_column!r} values")
    cutoffs[cutoff_column] = pd.to_numeric(cutoffs[cutoff_column], errors="coerce")

    result = original_df.copy()
    sales = pd.to_numeric(original_df[sales_column], errors="coerce")
    cutoff_lookup = cutoffs.set_index(family_column)[cutoff_column]

    for family in cutoff_lookup.index:
        result[f"{family}_above_onpromotion_cutoff"] = (
            original_df[family_column].eq(family)
            & sales.gt(cutoff_lookup.loc[family])
        ).fillna(False).astype(int)

    return result


def check_onehot_head(filename, onehot_column_includes="above"):
    """Save the first 100 rows with a one-hot value of 1 for the given feature column."""
    data = pd.read_csv(filename)
    one_hot_columns = [
        column for column in data.columns
        if onehot_column_includes in column.lower()
    ]
    rows_with_one = data.loc[data[one_hot_columns].eq(1).any(axis=1)].head(100)
    rows_with_one.to_csv("featureEngineeredData/first100WithOneHot.csv", index=False)
    return rows_with_one



if __name__ == "__main__":
    data = pd.read_csv("featureEngineeredData/trainWithStoreLocationFeatures.csv")
    find_one_hot_encoding_inconsistency(data, ["city", "state", "type", "cluster"])

    