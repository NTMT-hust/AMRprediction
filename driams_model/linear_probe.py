from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)
from sklearn.pipeline import make_pipeline

# Change this if your output directory differs.
ROOT = Path(__file__).resolve().parent / "runs" / "driams_pretrain" / "b-only"

def load_embeddings(split):
    emb_path = ROOT / f"embeddings_{split}.npz"
    meta_path = ROOT / f"metadata_{split}.csv"

    # Handles common NPZ formats: key "embeddings", or a single stored array.
    with np.load(emb_path, allow_pickle=False) as data:
        if "embeddings" in data.files:
            X = data["embeddings"]
        elif len(data.files) == 1:
            X = data[data.files[0]]
        else:
            raise ValueError(
                f"Cannot identify embedding array in {emb_path}. "
                f"Keys found: {data.files}"
            )

    meta = pd.read_csv(meta_path)
    if "species" not in meta.columns:
        raise ValueError(
            f"'species' column missing in {meta_path}. "
            f"Columns found: {meta.columns.tolist()}"
        )

    if len(X) != len(meta):
        raise ValueError(
            f"{split}: {len(X)} embeddings but {len(meta)} metadata rows. "
            "Their row order/length must match."
        )

    # Remove rows without species labels, keeping metadata and embeddings aligned.
    labels = meta["species"].astype("string").str.strip()
    valid = labels.notna() & labels.ne("") & labels.ne("nan")
    return np.asarray(X[valid.to_numpy()], dtype=np.float32), labels[valid].astype(str).to_numpy()

X_train, y_train = load_embeddings("train")
X_val, y_val = load_embeddings("val")
X_test, y_test = load_embeddings("test")

print("Shapes:", X_train.shape, X_val.shape, X_test.shape)
print("Species counts:", len(np.unique(y_train)), len(np.unique(y_val)), len(np.unique(y_test)))

# Train labels define the known class set. Species never observed during training
# cannot be predicted by a standard closed-set classifier.
known = set(y_train)
val_mask = np.isin(y_val, list(known))
test_mask = np.isin(y_test, list(known))

if not val_mask.any():
    raise ValueError("No validation samples have species labels seen during training.")
if not test_mask.any():
    raise ValueError("No test samples have species labels seen during training.")

if (~test_mask).any():
    print(f"Warning: {(~test_mask).sum()} test samples belong to species absent from training; "
          "they are excluded from closed-set metrics.")

# Standardize using training statistics only. Tune C on validation macro-F1.
best = None
for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C,
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        ),
    )
    clf.fit(X_train, y_train)
    pred_val = clf.predict(X_val[val_mask])
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_val[val_mask], pred_val, average="macro", zero_division=0
    )
    print(f"C={C:<6} validation macro-F1={macro_f1:.4f}")

    if best is None or macro_f1 > best["macro_f1"]:
        best = {"C": C, "macro_f1": macro_f1, "model": clf}

print(f"\nSelected C={best['C']} (validation macro-F1={best['macro_f1']:.4f})")

# Final test evaluation using the selected model. Do not tune on test results.
pred_test = best["model"].predict(X_test[test_mask])
yt = y_test[test_mask]

p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
    yt, pred_test, average="macro", zero_division=0
)
p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
    yt, pred_test, average="weighted", zero_division=0
)

print("\n=== LINEAR PROBE: TEST RESULTS ===")
print(f"Accuracy:          {accuracy_score(yt, pred_test):.4f}")
print(f"Balanced accuracy: {balanced_accuracy_score(yt, pred_test):.4f}")
print(f"Macro precision:   {p_macro:.4f}")
print(f"Macro recall:      {r_macro:.4f}")
print(f"Macro F1:          {f1_macro:.4f}")
print(f"Weighted F1:       {f1_weighted:.4f}")
print("\nPer-species report:")
print(classification_report(yt, pred_test, zero_division=0))
