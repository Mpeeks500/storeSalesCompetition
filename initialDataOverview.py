import pandas as pd
import matplotlib.pyplot as plt

def load_train_data(path="originalData/train.csv"):
    return pd.read_csv(path)


def print_unique_value_counts(dataframe, columns):
    if isinstance(columns, str):
        columns = [columns]

    for column in columns:
        values = dataframe[column]
        print(f"Number of 0 values in {column}: {(values == 0).sum()}")
        print(values[values != 0].value_counts(dropna=False))
        print("\n")


def plot_binned_column(dataframe, column, bin_width=1):
    """Plot the number of values in each fixed-width bin."""
    values = dataframe[column]
    print(f"Number of 0 values in {column}: {(values == 0).sum()}")
    values = values.dropna()
    values = values[values != 0]
    bin_numbers = (values // bin_width).astype(int)
    bin_counts = bin_numbers.value_counts().sort_index()

    bin_labels = [f"{number * bin_width:g}-{(number + 1) * bin_width:g}" for number in bin_counts.index]

    bin_counts.plot(kind="bar", x=bin_labels)
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.title(f"Distribution of {column}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def numerical_column_stats(dataframe, column):
	"""Return descriptive statistics, including the 5-number summary, excluding zeros."""
	col = dataframe[column]
	print(f"Number of 0 values in {column}: {(col == 0).sum()}")
	col = col.dropna()
	col = col[col != 0]
	return pd.DataFrame({
		"average": [round(col.mean(), 2)],
		"standard_deviation": [round(col.std(), 2)],
		"min": [round(col.min(), 2)],
		"q1": [round(col.quantile(0.25), 2)],
		"median": [round(col.median(), 2)],
		"q3": [round(col.quantile(0.75), 2)],
		"max": [round(col.max(), 2)],
	})


def plot_boxplot_by_column(dataframe, value_column, group_column=None, whis=1.5):
    """Plot a box-and-whisker chart with labeled quartiles."""

    def count_outliers(values):
        values = values.dropna()
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        lower_bound = q1 - whis * (q3 - q1)
        upper_bound = q3 + whis * (q3 - q1)
        return int(((values < lower_bound) | (values > upper_bound)).sum())

    def label_quartiles(values, x_position):
        q1 = values.quantile(0.25)
        median = values.median()
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - whis * iqr
        upper_bound = q3 + whis * iqr
        minimum = values[values >= lower_bound].min()
        maximum = values[values <= upper_bound].max()
        for name, quartile in (
            ("Min", minimum),
            ("Q1", q1),
            ("Median", median),
            ("Q3", q3),
            ("Max", maximum),
        ):
            text_offset = (-8, 5) if name in ("Min", "Max") else (6, 5)
            horizontal_alignment = "right" if name in ("Min", "Max") else "left"
            plt.annotate(
                f"{name}: {quartile:.2f}",
                xy=(x_position, quartile),
                xytext=text_offset,
                textcoords="offset points",
                fontsize=8,
                va="center",
                ha=horizontal_alignment,
            )

    boxplot_style = dict(
        whis=whis,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 2},
        boxprops={"facecolor": "none", "edgecolor": "black", "alpha": 0.6},
        whiskerprops={"color": "black", "alpha": 0.6},
        capprops={"color": "black", "alpha": 0.6},
    )

    if group_column:
        group_summaries = []
        for label, values in dataframe.groupby(group_column)[value_column]:
            zero_count = (values == 0).sum()
            group_size = len(values)
            nonzero_values = values.dropna()
            nonzero_values = nonzero_values[nonzero_values != 0]

            if nonzero_values.empty:
                outlier_count = 0
                inlier_values = nonzero_values
                values_without_outliers = values.dropna()
            else:
                q1 = nonzero_values.quantile(0.25)
                q3 = nonzero_values.quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - whis * iqr
                upper_bound = q3 + whis * iqr

                outlier_mask = (
                    (nonzero_values < lower_bound)
                    | (nonzero_values > upper_bound)
                )
                outlier_count = int(outlier_mask.sum())
                inlier_values = nonzero_values[~outlier_mask]
                values_without_outliers = values.dropna()
                values_without_outliers = values_without_outliers[
                    (values_without_outliers == 0)
                    | values_without_outliers.between(lower_bound, upper_bound)
                ]

            most_common = inlier_values.value_counts().head(3)
            common_values = []
            for rank in range(3):
                if rank < len(most_common):
                    value = most_common.index[rank]
                    count = int(most_common.iloc[rank])
                else:
                    value = float("nan")
                    count = 0
                common_values.extend((
                    round(value, 2),
                    count,
                    round(count / group_size, 5) if group_size else 0,
                ))

            zero_percentage = round(zero_count / group_size, 5) if group_size else 0
            outlier_percentage = round(outlier_count / group_size, 5) if group_size else 0

            if inlier_values.empty:
                summary = pd.Series(index=[0, 0.25, 0.5, 0.75, 1], dtype=float)
                average_with_summary = float("nan")
            else:
                summary = inlier_values.quantile([0, 0.25, 0.5, 0.75, 1])
                average_with_summary = inlier_values.mean()

            group_summaries.append({
                "group_column_value": label,
                "0_count": zero_count,
                "0_percent": zero_percentage,
                "outlier_count": outlier_count,
                "outlier_percent": outlier_percentage,
                "min": round(summary.loc[0], 2),
                "Q1": round(summary.loc[0.25], 2),
                "median": round(summary.loc[0.5], 2),
                "Q3": round(summary.loc[0.75], 2),
                "max": round(summary.loc[1], 2),
                "average_with_0s": round(values_without_outliers.mean(), 2),
                "average_with_outliers": round(nonzero_values.mean(), 2),
                "average_with_summary": round(average_with_summary, 2),
                "all_values_average": round(values.mean(), 2),
                "mode": common_values[0],
                "mode_count": common_values[1],
                "mode_percent": common_values[2],
                "second_mode": common_values[3],
                "second_mode_count": common_values[4],
                "second_mode_percent": common_values[5],
                "third_mode": common_values[6],
                "third_mode_count": common_values[7],
                "third_mode_percent": common_values[8],

            })

            print(f"Number of 0 values in {value_column} for {group_column}={label}: {zero_count}")
            print(f"Percentage of group that is 0: {zero_percentage:.5f}")
            print(f"Outliers in {value_column} for {group_column}={label}: {outlier_count}")
            print(f"Percentage of group that is an outlier: {outlier_percentage:.5f}")

            if inlier_values.empty:
                print("Five-number summary (excluding 0s and outliers): unavailable")
            else:
                print("Five-number summary (excluding 0s and outliers):")
                print(
                    f"Min: {summary.loc[0]:.2f}, "
                    f"Q1: {summary.loc[0.25]:.2f}, "
                    f"Median: {summary.loc[0.5]:.2f}, "
                    f"Q3: {summary.loc[0.75]:.2f}, "
                    f"Max: {summary.loc[1]:.2f}"
                )
            print()
        pd.DataFrame(group_summaries).to_csv(
            f"{value_column}_{group_column}_summary.csv", index=False
        )
        return
    else:
        values = dataframe[value_column]
        zero_count = (values == 0).sum()
        print(f"Number of 0 values in {value_column}: {zero_count}")
        print(f"Percentage of dataset that is 0: {zero_count / len(dataframe):.5f}")
        values = values.dropna()
        values = values[values != 0]
        plt.boxplot([values], **boxplot_style)
        plt.title(f"Distribution of {value_column}")
        plt.xlabel(value_column)
        outlier_count = count_outliers(values)
        print(f"Outliers in {value_column}: {outlier_count}")
        print(f"Percentage of dataset that is an outlier: {outlier_count / len(dataframe):.5f}")
        if not values.empty:
            label_quartiles(values, 1)
            

    plt.ylabel(value_column)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    train_data = load_train_data()
    liquor_wine_beers = train_data[
        train_data["family"] == "LIQUOR,WINE,BEER"
    ]
    print(liquor_wine_beers.head())
    