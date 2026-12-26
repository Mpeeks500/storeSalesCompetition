import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from initialDataOverview import load_train_data


def combine_entries(dataframe, group_column, sum_column, remove_columns=None, by_date=True, date_column="date"):
	"""Combine matching rows, optionally by day or across the whole file."""
	if group_column not in dataframe.columns:
		raise ValueError(f"Group column '{group_column}' was not found in the data")
	group_columns = [group_column]
	if by_date:
		if date_column not in dataframe.columns:
			raise ValueError(f"Date column '{date_column}' was not found in the data")
		date_data = dataframe.copy()
		date_data[date_column] = pd.to_datetime(date_data[date_column]).dt.normalize()
		group_columns = [date_column, group_column]
		value_columns = [column for column in date_data.columns if column not in group_columns]
		combined = date_data.groupby(group_columns, as_index=False).agg(
			{column: ("sum" if column == sum_column else "first") for column in value_columns}
		)
	else:
		value_columns = [column for column in dataframe.columns if column != group_column]
		combined = dataframe.groupby(group_column, as_index=False).agg(
			{column: ("sum" if column == sum_column else "first") for column in value_columns}
		)
	if remove_columns:
		combined = combined.drop(columns=remove_columns, errors="ignore")
	return combined
	



def plot_sales_time_series(sales_per_day, date_column="date", sales_column="sales", csv_filename=None):
	"""Plot daily sales alongside short- and long-term trend lines."""
	plot_data = sales_per_day[[date_column, sales_column]].copy()
	plot_data[date_column] = pd.to_datetime(plot_data[date_column])
	plot_data = (
		plot_data.sort_values(date_column)
		.groupby(date_column, as_index=False)[sales_column]
		.sum()
		.set_index(date_column)
		.asfreq("D", fill_value=0)
	)
	plot_data["7_day_average"] = plot_data[sales_column].rolling(window=7, min_periods=1).mean()
	plot_data["30_day_average"] = plot_data[sales_column].rolling(window=30, min_periods=1).mean()

	fig, ax = plt.subplots(figsize=(12, 6))
	ax.plot(plot_data.index, plot_data[sales_column], color="steelblue", alpha=0.35, label="Daily sales")
	ax.plot(plot_data.index, plot_data["7_day_average"], color="darkorange", linewidth=1.5, label="7-day average")
	ax.plot(
		plot_data.index,
		plot_data["30_day_average"],
		color="firebrick",
		linewidth=2.5,
		label="30-day average",
	)
	if csv_filename:
		plot_data.reset_index()[[date_column, "30_day_average"]].iloc[::30].rename(
			columns={date_column: "date", "30_day_average": "30_day_average_label"}
		).to_csv(csv_filename, index=False)

	ax.set_title("Total Daily Sales Over Time")
	ax.set_xlabel("Date")
	ax.set_ylabel("Sales")
	ax.grid(True, alpha=0.3)
	ax.legend()
	fig.autofmt_xdate()
	fig.tight_layout()
	plt.savefig("sales_time_series.png", dpi=150)
	plt.show()






if __name__ == "__main__":
    combine_entries(load_train_data("trainWithSalePercentage.csv"), group_column="family", sum_column="sales_daily_percentage").to_csv("dailySalesPercentByFamily.csv", index=False)