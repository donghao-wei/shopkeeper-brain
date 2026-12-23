import sys

from processor.query_processor.state import QueryGraphState
from processor.query_processor.nodes.node_search_embedding import (
    step_1_validate_and_get_data,       # 复用：取参数 + 校验
    step_2_select_chunks_in_milvus,     # 复用：向量化 + 混合检索
    step_3_after_deal_milvus_result,    # 复用：结果格式化
)
from utils.task_utils import add_running_task, add_done_task
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from common.logging.logger import logger, node_log, step_log

MAX_HYDE_CHARS = 500     # 假答案最长字数，防止模型啰嗦


@node_log("node_search_embedding_hyde")
def node_search_embedding_hyde(state: QueryGraphState):
    """节点功能：HyDE 检索——先让大模型写假答案，再用假答案去向量库检索"""
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))

    # 1. 取参数（和普通向量检索完全一样）
    item_names, rewritten_query = step_1_validate_and_get_data(state)

    # 2. 让大模型写一段"假的说明书原文"
    hyde_doc = step_2_generate_hyde_doc(item_names, rewritten_query)

    # 3. 用假答案去检索；假答案生成失败就返回空，别拿原问题凑数
    chunks: list[dict] = []
    if hyde_doc:
        response = step_2_select_chunks_in_milvus(item_names, hyde_doc)
        chunks = step_3_after_deal_milvus_result(response)

    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    return {"hyde_embedding_chunks": chunks}


@step_log("step_2_generate_hyde_doc")
def step_2_generate_hyde_doc(item_names: list[str], rewritten_query: str) -> str:
    try:
        prompt = load_prompt("hyde_doc", item_names="、".join(item_names), query=rewritten_query)
        doc = (get_llm_client().invoke(prompt).content or "").strip()
        doc = doc[:MAX_HYDE_CHARS]
        logger.info(f"HyDE 假答案: {doc}")
        return doc
    except Exception as e:
        logger.warning(f"HyDE 假答案生成失败，本路跳过: {e}")
        return ""


if __name__ == "__main__":
    test_state = {
        "session_id": "test_hyde_001",
        "rewritten_query": "HAK 180 烫金机温度设置不对，烫金图案烫不牢怎么办",
        "item_names": ["HAK 180 烫金机"],
        "is_stream": False,
    }
    result = node_search_embedding_hyde(test_state)
    chunks = result["hyde_embedding_chunks"]
    print(f"\n>>> HyDE 检索到 {len(chunks)} 条")
    for c in chunks:
        print(f"  {c.get('score'):.3f} | {c.get('title')} | {c.get('chunk_id')}")