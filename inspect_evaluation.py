import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parent

file_path = (
    base_dir
    / "results"
    / "evaluation_results.csv"
)

df = pd.read_csv(file_path)

print("字段：")
print(df.columns.tolist())

print("\n前 5 条：")
print(df.head().to_string(index=False))

print("\n数据量：", len(df))