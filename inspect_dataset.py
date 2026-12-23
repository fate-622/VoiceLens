import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parent
file_path = base_dir / "data" / "annotations" / "fleurs_samples.csv"

df = pd.read_csv(file_path)

print("数据表字段：")
print(df.columns.tolist())

print("\n前 5 条数据：")
print(df.head().to_string(index=False))

print("\n数据总量：", len(df))