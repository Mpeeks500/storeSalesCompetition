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
		"average": [col.mean()],
		"standard_deviation": [col.std()],
		"min": [col.min()],
		"q1": [col.quantile(0.25)],
		"median": [col.median()],
		"q3": [col.quantile(0.75)],
		"max": [col.max()],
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
                f"{name}: {quartile:g}",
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
        grouped = list(dataframe.groupby(group_column)[value_column])
        filtered_grouped = [(label, values.dropna()[values.dropna() != 0]) for label, values in grouped]
        groups = [values.to_numpy() for _, values in filtered_grouped]
        labels = [str(label) for label, _ in filtered_grouped]
        plt.boxplot(groups, tick_labels=labels, **boxplot_style)
        plt.title(f"Distribution of {value_column} by {group_column}")
        plt.xlabel(group_column)

        dataset_size = len(dataframe)
        for position, (label, (_, values)) in enumerate(zip(labels, grouped), start=1):
            nonzero_values = values.dropna()[values.dropna() != 0]
            zero_count = (values == 0).sum()
            outlier_count = count_outliers(nonzero_values)
            print(f"Number of 0 values in {value_column} for {group_column}={label}: {zero_count}")
            print(f"Percentage of dataset that is 0: {zero_count / dataset_size * 100:.2f}%")
            print(f"Outliers in {value_column} for {group_column}={label}: {outlier_count}")
            print(f"Percentage of dataset that is an outlier: {outlier_count / dataset_size * 100:.2f}%")
            if not nonzero_values.empty:
                label_quartiles(nonzero_values, position)
    else:
        values = dataframe[value_column]
        zero_count = (values == 0).sum()
        print(f"Number of 0 values in {value_column}: {zero_count}")
        print(f"Percentage of dataset that is 0: {zero_count / len(dataframe) * 100:.2f}%")
        values = values.dropna()
        values = values[values != 0]
        plt.boxplot([values], **boxplot_style)
        plt.title(f"Distribution of {value_column}")
        plt.xlabel(value_column)
        outlier_count = count_outliers(values)
        print(f"Outliers in {value_column}: {outlier_count}")
        print(f"Percentage of dataset that is an outlier: {outlier_count / len(dataframe) * 100:.2f}%")
        if not values.empty:
            label_quartiles(values, 1)

    plt.ylabel(value_column)
    plt.tight_layout()
    plt.show()




if __name__ == "__main__":
    df = load_train_data()
    print(len(df))
    plot_boxplot_by_column(df, "sales", group_column="family")