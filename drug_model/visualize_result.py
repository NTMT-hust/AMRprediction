import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

result_path = Path(
    __file__
).resolve().parent / "drug_embeddings_improved" / "training_history.csv"

df = pd.read_csv(result_path)

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(df["epoch"], df["train_loss"], label="Training loss")
ax.plot(df["epoch"], df["val_loss"], label="Validation loss")

ax.set(title="Training history", xlabel="Epoch", ylabel="Loss")
ax.grid(True, alpha=0.25)
ax.legend(frameon=False)
fig.tight_layout()

output_path = result_path.with_name("training_history.png")
fig.savefig(output_path, dpi=180, bbox_inches="tight")
plt.show()

print(f"Plot saved to: {output_path}")
