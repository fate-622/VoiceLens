
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "results" / "acoustic_error_merged.csv"
)

ja = df[df["language"] == "ja"].dropna(
    subset=["duration_seconds", "character_count", "CER"]
)

print("日语有效样本数：", len(ja))

pairs = [
    ("duration_seconds", "character_count"),
    ("character_count", "CER"),
    ("duration_seconds", "CER")
]

for x, y in pairs:
    r, p = pearsonr(ja[x], ja[y])
    rho, sp = spearmanr(ja[x], ja[y])

    print(f"\n{x} 与 {y}")
    print(f"Pearson r = {r:.4f}, p = {p:.4f}")
    print(f"Spearman rho = {rho:.4f}, p = {sp:.4f}")

print("\n日语样本预览：")
print(
    ja[["audio_id", "duration_seconds", "character_count", "CER"]]
    .sort_values("duration_seconds")
    .to_string(index=False)
)
