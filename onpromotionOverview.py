from initialDataOverview import load_train_data
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import re
from scipy.stats import linregress


ONPROMOTION_THRESHOLDS = {
	"BEAUTY": 5,
	"BEVERAGES": 125,
	"BREAD/BAKERY": 37,
	"CLEANING": 75,
	"DAIRY": 60,
	"DELI": 27,
	"EGGS": 5,
	"GROCERY I": 225,
	"LADIESWEAR": 4,
	"LAWN AND GARDEN": 4,
	"LINGERIE": 4,
	"LIQUOR,WINE,BEER": 13,
	"MAGAZINES": 2,
	"MEATS": 25,
	"PERSONAL CARE": 30,
	"PLAYERS AND ELECTRONICS": 4,
	"POULTRY": 12,
	"PREPARED FOODS": 5,
	"PRODUCE": 50,
	"SCHOOL AND OFFICE SUPPLIES": 4,
	"SEAFOOD": 4,
}


def filter_onpromotion(df):
	"""Remove rows below the configured onpromotion threshold for their family."""
	thresholds = df["family"].map(ONPROMOTION_THRESHOLDS)
	return df[
		thresholds.notna()
		& (df["onpromotion"] > thresholds)
	]


def run_onpromotion_regressions(
    df=load_train_data(),
	csv_path="onpromotionStatistics/onpromotionRegressionAnalysis",
):
	"""Regress sales on onpromotion within ten units of each family's threshold."""
	results = []

	for family, threshold in ONPROMOTION_THRESHOLDS.items():
		best_result = None
		fallback_result = None
		for candidate_threshold in range(max(0, threshold - 10), threshold + 11):
			family_df = df.loc[
				(df["family"] == family)
				& (df["onpromotion"] > candidate_threshold),
				["onpromotion", "sales"],
			].dropna()
			x = family_df["onpromotion"].to_numpy()
			y = family_df["sales"].to_numpy()
			result = {
				"family": family,
				"threshold": candidate_threshold,
				"onpromotion_min": candidate_threshold,
				"onpromotion_max": float(family_df["onpromotion"].max()) if len(family_df) else np.nan,
				"sample_size": len(family_df),
				"coefficient": np.nan,
				"y_intercept": np.nan,
				"r_squared": np.nan,
				"p_value": np.nan,
				"standard_error": np.nan,
			}
			if len(family_df) > 20 and (
				fallback_result is None
				or abs(candidate_threshold - threshold) < abs(fallback_result["threshold"] - threshold)
			):
				fallback_result = result

			if len(family_df) > 20 and np.unique(x).size >= 2:
				regression = linregress(x, y)
				result.update({
					"coefficient": regression.slope,
					"y_intercept": regression.intercept,
					"r_squared": regression.rvalue ** 2,
					"p_value": regression.pvalue,
					"standard_error": regression.stderr,
				})

				if best_result is None or result["r_squared"] > best_result["r_squared"]:
					best_result = result

		results.append(best_result if best_result is not None else fallback_result or {
			"family": family,
			"threshold": threshold,
			"onpromotion_min": threshold,
			"onpromotion_max": np.nan,
			"sample_size": 0,
			"coefficient": np.nan,
			"y_intercept": np.nan,
			"r_squared": np.nan,
			"p_value": np.nan,
			"standard_error": np.nan,
		})


	if not csv_path.lower().endswith(".csv"):
		csv_path += ".csv"
	os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
	results_df = pd.DataFrame(results)
	results_df.to_csv(csv_path, index=False)
	return results_df


def filter_significant_regressions(df):
	"""Keep regressions with R-squared above 0.45 and p-value below 0.05."""
	return df.loc[
		(df["r_squared"] > 0.45)
		& (df["p_value"] < 0.05)
	].copy()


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
	filter_significant_regressions(run_onpromotion_regressions()).to_csv("onpromotionStatistics/onpromotionCutoffs.csv", index=False)