from initialDataOverview import load_train_data
import matplotlib.pyplot as plt
import numpy as np
import os
import re


def filter_onpromotion(df):
	"""Return rows where the onpromotion value is not zero."""
	return df[df["onpromotion"] != 0]


def plot_onpromotion_vs_sales(
	csv_path="onpromotionStatistics/filtered_onpromotion_data.csv",
	output_folder="onpromotion vs sales regression",
):
	"""Plot and save onpromotion versus sales with a regression line per family."""
	df = load_train_data(csv_path)
	families = sorted(df["family"].dropna().unique())
	os.makedirs(output_folder, exist_ok=True)

	for family in families:
		family_df = df[df["family"] == family]
		fig, ax = plt.subplots(figsize=(8, 6))
		x = family_df["onpromotion"].to_numpy()
		y = family_df["sales"].to_numpy()
		ax.scatter(x, y, alpha=0.7, s=5)

		if len(x) >= 2:
			slope, intercept = np.polyfit(x, y, 1)
			line_x = np.linspace(x.min(), x.max(), 100)
			ax.plot(line_x, slope * line_x + intercept, color="red")
			ax.text(
				0.05, 0.95,
				f"y = {slope:.3f}x + {intercept:.3f}",
				transform=ax.transAxes,
				verticalalignment="top",
			)

		ax.set_xlabel("onpromotion")
		ax.set_ylabel("sales")
		ax.set_title(str(family))
		fig.tight_layout()
		filename = re.sub(r'[<>:"/\\|?*]', "_", str(family)) + ".png"
		fig.savefig(os.path.join(output_folder, filename))
		plt.close(fig)




if __name__ == "__main__":
    plot_onpromotion_vs_sales()