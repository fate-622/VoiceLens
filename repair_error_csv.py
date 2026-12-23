import csv
import shutil
from pathlib import Path

base_dir = Path(__file__).resolve().parent

file_path = (
    base_dir
    / "data"
    / "annotations"
    / "error_analysis.csv"
)

backup_path = file_path.with_name("error_analysis_backup.csv")
temp_path = file_path.with_name("error_analysis_fixed.tmp")

# 1. 检查原文件和备份
if not file_path.exists():
    raise FileNotFoundError(f"找不到文件：{file_path}")

if backup_path.exists():
    raise FileExistsError(
        f"备份文件已存在：{backup_path}\n"
        "为避免覆盖，请先检查已有备份。"
    )

# 2. 创建原文件备份
shutil.copy2(file_path, backup_path)
print("已创建备份：", backup_path)

# 3. 读取 CSV
with open(file_path, "r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.reader(f))

header = rows[0]

if len(header) != 9:
    raise ValueError("表头不是 9 列，停止修复。")

fixed_rows = [header]
repair_count = 0

for row in rows[1:]:

    if len(row) == 9:
        fixed_rows.append(row)

    elif len(row) == 17:
        # 仅修复已经确认的 ja_006 / ja_027 粘连记录
        if not row[8].endswith("ja_027"):
            raise ValueError(
                f"发现无法确认的异常记录：{row}"
            )

        first_note = row[8][:-len("ja_027")]

        first_record = row[:8] + [first_note]
        second_record = ["ja_027"] + row[9:]

        if len(first_record) != 9 or len(second_record) != 9:
            raise ValueError("拆分后列数不正确，停止修复。")

        fixed_rows.append(first_record)
        fixed_rows.append(second_record)

        repair_count += 1

    else:
        raise ValueError(
            f"发现其他异常列数：{len(row)}，停止修复。"
        )

# 4. 写入临时文件
with open(temp_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(fixed_rows)

# 5. 再次验证临时文件
with open(temp_path, "r", encoding="utf-8-sig", newline="") as f:
    check_rows = list(csv.reader(f))

if not all(len(row) == 9 for row in check_rows):
    raise ValueError("修复后的文件验证失败，原文件未覆盖。")

# 6. 验证通过后替换原文件
temp_path.replace(file_path)

print("=" * 50)
print("修复完成！")
print("恢复的记录数：", repair_count)
print("当前数据记录数：", len(fixed_rows) - 1)
print("所有记录均为 9 列。")
print("原始备份保存在：", backup_path)