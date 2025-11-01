from sklearn.model_selection import train_test_split
from data_utils import load_selected_columns, save_df


def main():
    features = [
        "Magnesium",
        "Total_phenols",
        "Color_intensity",
        "Nonflavanoid_phenols",
    ]
    print("Cargando datos y columnas seleccionadas...")
    df = load_selected_columns(features, target_name="tipo")
    print(f"Datos cargados. Registros: {len(df)}. Columnas: {list(df.columns)}")

    X = df[features]
    y = df["tipo"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.18, random_state=42, stratify=y
    )

    train = X_train.copy()
    train["tipo"] = y_train
    test = X_test.copy()
    test["tipo"] = y_test

    save_df(train, "output/train.csv")
    save_df(test, "output/test.csv")

    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    print("Partición completada. Archivos guardados en output/")


if __name__ == "__main__":
    main()
