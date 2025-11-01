
import os
import pandas as pd
import numpy as np
from data_utils import find_data_file, save_df


def filter_correlated(df, target_col="tipo", threshold=0.6):
    features = [c for c in df.columns if c != target_col]
    removed = []
    while True:
        corr = df[features].corr()
      
        abs_corr = corr.abs()
        np.fill_diagonal(abs_corr.values, 0)

        max_val = abs_corr.values.max()
        if max_val <= threshold:
            return features, corr, removed
   
        mean_abs = abs_corr.mean().sort_values(ascending=False)
        to_remove = mean_abs.index[0]
        removed.append(to_remove)
        features.remove(to_remove)


def main():
 
    train_path = "output/train.csv"
    test_path = "output/test.csv"
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("Train/Test files not found. Run scripts/q1_partition.py first.")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    print("Filtrando variables correlacionadas en train...")
    features, corr_matrix, removed = filter_correlated(train, target_col="tipo", threshold=0.6)

    print("Variables removidas por alta correlación:", removed)
    print("Matriz de correlación final (features restantes):")
    print(corr_matrix.loc[features, features])

    train_f = train[features + ["tipo"]]
    test_f = test[features + ["tipo"]]
    save_df(train_f, "output/train_filtered.csv")
    save_df(test_f, "output/test_filtered.csv")
    print("Guardado train_filtered.csv y test_filtered.csv en output/")


if __name__ == "__main__":
    main()
