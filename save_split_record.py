"""
Saves the record of the binary (legitimate vs phishing) train/test split used by run_experiments.py.

It repeats the same loading and filtering steps and the same train_test_split call
(test_size=0.25, stratified, random_state=42), but splits row numbers instead of texts,
so the saved file lists exactly which rows of the filtered dataset form the test set.

Usage:  python save_split_record.py data/raw outputs
Output: outputs/split_binary.csv   (columns: row, label, set)
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW, OUT = sys.argv[1], sys.argv[2]
RNG = 42

z = pd.read_csv(RAW + "/phishing_email.csv").rename(columns={"Email Text": "text", "Email Type": "etype"})
z = z[["text", "etype"]].dropna(subset=["text"])
z["text"] = z["text"].astype(str)
z = z[z["text"].str.strip().str.len() > 5]
z["label3"] = np.where(z["etype"] == "Safe Email", "legit", "human")

y = (z["label3"] == "human").astype(int).values            # 1 = phishing
rows = np.arange(len(z))
tr, te, ytr, yte = train_test_split(rows, y, test_size=0.25, stratify=y, random_state=RNG)

rec = pd.DataFrame({"row": np.concatenate([tr, te]),
                    "label": np.concatenate([ytr, yte]),
                    "set": ["train"] * len(tr) + ["test"] * len(te)}).sort_values("row")
rec["label"] = rec["label"].map({0: "legitimate", 1: "phishing"})
rec.to_csv(OUT + "/split_binary.csv", index=False)
print("filtered emails:", len(z), "| train:", len(tr), "| test:", len(te))
