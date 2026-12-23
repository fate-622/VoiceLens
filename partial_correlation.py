
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, t
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "results" / "acoustic_error_merged.csv"
)

ja = df[df["language"] == "ja"][
    ["duration_seconds", "character_count", "CER"]
].dropna()

def partial_correlation(data, x, y, control):
    """
    计算控制一个变量后的 Pearson 偏相关系数
    """

    x_values = data[x].to_numpy(dtype=float)
    y_values = data[y].to_numpy(dtype=float)
    z_values = data[control].to_numpy(dtype=float)

    # 对控制变量进行线性回归，提取残差
    z_matrix = np.column_stack([
        np.ones(len(z_values)),
        z_values
    ])

    x_residual = (
        x_values - z_matrix @ np.linalg.lstsq(
            z_matrix, x_values, rcond=None
        )[0]
    )

    y_residual = (
        y_values - z_matrix @ np.linalg.lstsq(
            z_matrix, y_values, rcond=None
        )[0]
    )

    r, _ = pearsonr(x_residual, y_residual)

    n = len(data)
    k = 1  # 控制变量数量

    t_value = r * np.sqrt(
        (n - k - 2) / (1 - r ** 2)
    )

    p_value = 2 * t.sf(
        abs(t_value),
        df=n - k - 2
    )

    return r, p_value


print("日语有效样本数：", len(ja))

# 1. 控制字符数，检验时长与 CER 的关系
r1, p1 = partial_correlation(
    ja,
    "duration_seconds",
    "CER",
    "character_count"
)

print("\n控制 character_count 后：")
print("duration_seconds 与 CER")
print(f"Partial r = {r1:.4f}")
print(f"p-value = {p1:.6f}")

# 2. 控制时长，检验字符数与 CER 的关系
r2, p2 = partial_correlation(
    ja,
    "character_count",
    "CER",
    "duration_seconds"
)

print("\n控制 duration_seconds 后：")
print("character_count 与 CER")
print(f"Partial r = {r2:.4f}")
print(f"p-value = {p2:.6f}")

# 3. 检查时长和字符数之间的相关程度
r3, p3 = pearsonr(
    ja["duration_seconds"],
    ja["character_count"]
)

print("\n时长与字符数的相关性：")
print(f"Pearson r = {r3:.4f}")
print(f"p-value = {p3:.6f}")
