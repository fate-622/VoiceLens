
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "annotations"
    / "error_analysis.csv"
)

OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

# 读取人工错误标注
df = pd.read_csv(INPUT_FILE)

# 去除空白错误类型
df["error_type"] = df["error_type"].fillna("").str.strip()
df = df[df["error_type"] != ""]

if df.empty:
    print("暂时没有可统计的错误标注。")
else:
    # 统计各错误类型数量
    summary = (
        df.groupby(["language", "error_type"])
        .size()
        .reset_index(name="count")
    )

    # 计算各语言内部的错误类型占比
    summary["percentage"] = (
        summary["count"]
        / summary.groupby("language")["count"].transform("sum")
        * 100
    ).round(2)

    # 保存统计结果
    output_file = OUTPUT_DIR / "error_type_summary.csv"

    summary.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== Error Type Analysis =====")
    print(summary.to_string(index=False))

    print(f"\n统计结果已保存至：{output_file}")

    # 统计人工核验情况
    print("\n===== Review Status =====")
    print(df.groupby(
        ["language", "review_status"]
    ).size().to_string())
