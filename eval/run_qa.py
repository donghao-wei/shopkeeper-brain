import csv
import json
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from processor.query_processor.main_graph import query_app
from utils.clients.mongo_history_utils import clear_history

base = Path(__file__).parent
with open(base / "eval_doc" / "qa.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

results = []
for i, row in enumerate(rows, 1):
    sid = f"eval_{int(time.time())}_{i}"   # 每题一个新会话，避免串题
    state = query_app.invoke({
        "session_id": sid,
        "original_query": row["question"],
        "is_stream": False,
    })
    docs = state.get("reranked_docs") or []
    contexts = [d.get("content", "") for d in docs]
    results.append({
        "question": row["question"],
        "answer": state.get("answer", ""),
        "contexts": contexts,
        "ground_truth": row["answer"],
    })
    clear_history(sid)                     # 删掉评估产生的聊天记录

    print(f"\n===== 第 {i} 题：{row['question']}")
    print("系统答案：", state.get("answer", ""))
    print("资料条数：", len(docs), "｜首条字段：", list(docs[0].keys()) if docs else "无")
    print("资料字数：", [len(c) for c in contexts])

out = base / "qa_results.json"
out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n已保存：", out)