import json
import os
from pathlib import Path

os.environ["RAGAS_DO_NOT_TRACK"] = "true"      # 关掉 RAGAS 的匿名统计上报

from dotenv import load_dotenv
load_dotenv()

from datasets import Dataset
from langchain_core.embeddings import Embeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (answer_correctness, answer_relevancy,
                           context_precision, context_recall, faithfulness)
from ragas.run_config import RunConfig

from utils.lm.embedding_utils import generate_embeddings
from utils.lm.lm_utils import get_llm_client


class ProjectBGEEmbeddings(Embeddings):
    """把项目里的 BGE-M3 包装成 RAGAS 能用的样子"""

    def embed_documents(self, texts):
        return generate_embeddings(list(texts))["dense"] if texts else []

    def embed_query(self, text):
        return self.embed_documents([text])[0]


base = Path(__file__).parent
rows = json.loads((base / "qa_results.json").read_text(encoding="utf-8"))
dataset = Dataset.from_dict({
    key: [r[key] for r in rows]
    for key in ("question", "answer", "contexts", "ground_truth")
})

embeddings = ProjectBGEEmbeddings()
embeddings.embed_query("预热")                  # 先把模型加载好

answer_relevancy.strictness = 1                # 每题只反问 1 次，兼容通义接口
metrics = [faithfulness, answer_relevancy, context_precision,
           context_recall, answer_correctness]

result = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=LangchainLLMWrapper(get_llm_client(json_mode=True)),
    embeddings=LangchainEmbeddingsWrapper(embeddings),
    run_config=RunConfig(max_workers=2, timeout=180),
    raise_exceptions=False,                    # 某一格算不出来记为 NaN，不中断
)

df = result.to_pandas()
names = [m.name for m in metrics]
print("\n========== 每题分数 ==========")
for i, row in df.iterrows():
    print(f"\n第 {i + 1} 题：{rows[i]['question']}")
    for n in names:
        print(f"   {n:<20}{row[n]:.2f}")

print("\n========== 平均分 ==========")
for n in names:
    print(f"   {n:<20}{df[n].mean():.2f}")

out = base / "eval_results.csv"
df.to_csv(out, index=False, encoding="utf-8-sig")
print("\n详细结果已保存：", out)