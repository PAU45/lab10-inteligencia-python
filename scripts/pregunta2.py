
import os
import joblib
import pandas as pd
from xgboost import XGBClassifier


def main():
    train_path = "output/train.csv"
    if not os.path.exists(train_path):
        raise FileNotFoundError("Train file not found. Run scripts/q1_partition.py first.")
    df = pd.read_csv(train_path)
    if "tipo" not in df.columns:
        raise KeyError("'tipo' column not found in train data.")

    X = df.drop(columns=["tipo"])
    y = df["tipo"]

    print("Entrenando XGBClassifier...")
    model = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42)
    model.fit(X, y)


    print("Modelo entrenado. Parámetros:")
    print(model.get_params())
    try:
        fi = dict(zip(X.columns, model.feature_importances_))
        print("Feature importances:")
        for k, v in fi.items():
            print(f"  {k}: {v:.4f}")
    except Exception:
        pass

    os.makedirs("output", exist_ok=True)
    joblib.dump(model, "output/xgb_model.joblib")
    print("Modelo guardado en output/xgb_model.joblib")


if __name__ == "__main__":
    main()
