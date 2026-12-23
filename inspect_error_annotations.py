
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

file_path = (
    BASE_DIR
    / "data"
    / "annotations"
    / "error_analysis.csv"
)

print("正在检查人工错误标注文件...")
print("文件路径：", file_path)

if not file_path.exists():
    print("\n错误：没有找到 error_analysis.csv")
    print("请检查 data/annotations 文件夹。")
    raise SystemExit

try:
    df = pd.read_csv(file_path, encoding="utf-8-sig")

    print("\n========== 基本信息 ==========")
    print("记录数量：", len(df))
    print("字段名称：", df.columns.tolist())

    print("\n========== 前 10 条记录 ==========")
    print(df.head(10).to_string(index=False))

    print("\n========== 语言分布 ==========")
    if "language" in df.columns:
        print(df["language"].value_counts(dropna=False))

    print("\n========== 错误类型分布 ==========")
    if "error_type" in df.columns:
        print(df["error_type"].value_counts(dropna=False))

    print("\n========== 核验状态分布 ==========")
    if "review_status" in df.columns:
        print(df["review_status"].value_counts(dropna=False))

    print("\n========== 缺失值检查 ==========")
    print(df.isnull().sum())

    print("\n检查完成！")

except Exception as e:
    print("\n读取文件时发生错误：")
    print(type(e).__name__, e)
