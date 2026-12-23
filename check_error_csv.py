
import csv
from pathlib import Path

file_path = (
    Path(__file__).resolve().parent
    / "data"
    / "annotations"
    / "error_analysis.csv"
)

print("检查文件：", file_path)
print("=" * 60)

with open(file_path, "r", encoding="utf-8-sig", newline="") as f:

    reader = csv.reader(f)

    for line_number, row in enumerate(reader, start=1):

        print(
            f"Line {line_number}: "
            f"{len(row)} columns"
        )

        if len(row) != 9:
            print("发现异常行：")
            print(row)
            print("-" * 60)

print("检查完成。")
