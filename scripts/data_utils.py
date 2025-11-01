import os
import pandas as pd
from pathlib import Path


def find_data_file():

    root = Path(__file__).resolve().parents[1]
    candidates = [root / "data_vino.csv", root / "data_vino-1.csv", root / "data_vino-1.CSV"]
    for p in candidates:
        if p.exists():
            return str(p)

    for p in root.glob("*.csv"):
        if "vino" in p.name.lower():
            return str(p)
    raise FileNotFoundError("No data_vino file found in workspace. Place 'data_vino.csv' or 'data_vino-1.csv' in the repo root.")


def _match_columns(df, desired_cols):

    actual = {c.lower(): c for c in df.columns}
    mapped = {}
    for col in desired_cols:
        target = col.lower()
        if target in actual:
            mapped[col] = actual[target]
        else:
    
            for a in actual:
                if a.replace('_','') == target.replace('_',''):
                    mapped[col] = actual[a]
                    break
    return mapped


def load_selected_columns(desired_features, target_name="tipo"):
    path = find_data_file()
   
    df = pd.read_csv(path)
   
    if df.shape[1] == 1:
        first_col = df.columns[0]
        first_val = str(df.iloc[0, 0]) if df.shape[0] > 0 else ""
        if ";" in first_col or ";" in first_val:
            df = pd.read_csv(path, sep=';')

    df.columns = [c.strip() for c in df.columns]
    needed = desired_features + [target_name]
    mapping = _match_columns(df, needed)
    missing = [c for c in needed if c not in mapping]
    if missing:
        raise KeyError(f"No matching columns found for: {missing}. Found columns: {list(df.columns)}")
    cols = [mapping[c] for c in needed]
    df_sel = df[cols].copy()

    rename_map = {mapping[target_name]: target_name}
    for f in desired_features:
        rename_map[mapping[f]] = f
    df_sel = df_sel.rename(columns=rename_map)
    return df_sel


def save_df(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
