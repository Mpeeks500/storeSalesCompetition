import pandas as pd

def load_train_data(path="originalData/train.csv"):
    return pd.read_csv(path)


def print_unique_value_counts(dataframe, columns):
    if isinstance(columns, str):
        columns = [columns]

    for column in columns:
        print(dataframe[column].value_counts(dropna=False))
        print("\n")


if __name__ == "__main__":
    df = load_train_data()
    print(df.head())
    print_unique_value_counts(df, ["store_nbr", "family", "sales", "onpromotion"])