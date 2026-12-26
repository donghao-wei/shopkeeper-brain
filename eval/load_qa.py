import csv
from pathlib import Path

# 从本文件所在目录出发找考卷
csv_path = Path(__file__).parent / "eval_doc" / "qa.csv"

with open(csv_path, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

print(f"共读到 {len(rows)} 道题")
for i, row in enumerate(rows, 1):
    print(i, row["question"])
    print("   参考答案：", row["answer"])