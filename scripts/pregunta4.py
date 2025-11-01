"""
Pregunta 4: Calcular AUC y Accuracy en la data test usando el modelo entrenado.
Ejecutar: python scripts/q4_metrics.py
"""
import os
import joblib
import pandas as pd
from sklearn import metrics


def main():
    model_path = "output/xgb_model.joblib"
    test_path = "output/test_filtered.csv"
    if not os.path.exists(model_path):
        raise FileNotFoundError("Modelo no encontrado. Ejecute scripts/q2_xgb_train.py primero.")
    if not os.path.exists(test_path):
   
        test_path = "output/test.csv"
        if not os.path.exists(test_path):
            raise FileNotFoundError("Test file not found. Run q1 and q3 first.")

    model = joblib.load(model_path)
    df = pd.read_csv(test_path)
    if "tipo" not in df.columns:
        raise KeyError("'tipo' not found in test data.")

    X_test = df.drop(columns=["tipo"])
    y_test = df["tipo"]

  
    y_pred = model.predict(X_test)
    try:
        y_proba = model.predict_proba(X_test)
    except Exception:
        y_proba = None

    acc = metrics.accuracy_score(y_test, y_pred)
    print(f"Accuracy (test): {acc:.4f}")


    if y_proba is not None:
        try:
            if len(set(y_test)) > 2:
                auc = metrics.roc_auc_score(y_test, y_proba, multi_class="ovr", average='weighted')
            else:
         
                auc = metrics.roc_auc_score(y_test, y_proba[:, 1])
            print(f"AUC (test): {auc:.4f}")
        except Exception as e:
            print("No se pudo calcular AUC:", e)
    else:
        print("Modelo no soporta predict_proba; AUC no calculable.")


if __name__ == "__main__":
    main()
