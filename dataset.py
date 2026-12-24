import pandas as pd

if DATA_PATH.exists():
    raw = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "message"], dtype=str)
    required = {"label", "message"}
    assert required.issubset(raw.columns), f"Missing columns: {required - set(raw.columns)}"
    raw = raw.dropna(subset=["label", "message"])
    raw["label"] = raw["label"].str.strip().str.lower()
    raw["message"] = raw["message"].astype(str).str.strip()
    raw = raw[raw["label"].isin(["ham", "spam"]) & raw["message"].ne("")]
    raw = raw.drop_duplicates(subset="message").reset_index(drop=True)
    print(f"Loaded {len(raw):,} valid unique messages; missing values:\n{raw.isna().sum()}")
else:
    raw = pd.DataFrame(columns=["label", "message"])
    print("Dataset missing. From the project root run: python ml/train.py (downloads the UCI archive).")
