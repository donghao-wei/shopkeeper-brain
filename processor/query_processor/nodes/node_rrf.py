import sys
from utils.task_utils import add_done_task, add_running_task
from common.logging.logger import node_log, logger, step_log

RRF_K = 60
RRF_TOP_N = 5            # 融合后保留几条（后面 Rerank 还会再筛）
WEIGHT_EMBEDDING = 0.5   # 向量检索这一路的权重
WEIGHT_HYDE = 0.5        # HyDE 这一路的权重


@node_log("node_rrf")
def node_rrf(state):
    """节点功能：把多路检索结果按名次融合、去重"""
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    embedding_chunks, hyde_chunks = step_1_get_data(state)
    rrf_chunks = step_2_rrf_rank([
        (WEIGHT_EMBEDDING, embedding_chunks),
        (WEIGHT_HYDE, hyde_chunks),
    ])
    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    return {"rrf_chunks": rrf_chunks}


@step_log("step_1_get_data")
def step_1_get_data(state):
    embedding_chunks = state.get("embedding_chunks") or []
    hyde_chunks = state.get("hyde_embedding_chunks") or []
    if not embedding_chunks and not hyde_chunks:
        logger.warning("两路检索结果都为空，没有可融合的内容")
    return embedding_chunks, hyde_chunks


@step_log("step_2_rrf_rank")
def step_2_rrf_rank(data_list, k: int = RRF_K, top_n: int = RRF_TOP_N):
    score_dict: dict = {}     # chunk_id -> 累计得分
    chunk_dict: dict = {}     # chunk_id -> 资料本身（只留一份）
    for weight, chunks in data_list:
        for rank, chunk in enumerate(chunks, start=1):    # 名次从 1 开始
            chunk_id = chunk.get("chunk_id")
            if chunk_id is None:
                continue
            score_dict[chunk_id] = score_dict.get(chunk_id, 0.0) + weight / (k + rank)
            chunk_dict.setdefault(chunk_id, chunk)

    rrf_chunks = [{**chunk, "score": score_dict[cid]} for cid, chunk in chunk_dict.items()]
    rrf_chunks.sort(key=lambda c: c["score"], reverse=True)
    logger.info(f"融合前共 {len(chunk_dict)} 条（已去重），保留前 {top_n} 条")
    return rrf_chunks[:top_n]


if __name__ == "__main__":
    def mk(cid):
        return {"chunk_id": cid, "content": f"内容{cid}", "type": "milvus"}

    test_state = {
        "session_id": "test_rrf",
        "is_stream": False,
        "embedding_chunks":      [mk("A"), mk("B"), mk("D")],   # 向量路：A第1 B第2 D第3
        "hyde_embedding_chunks": [mk("C"), mk("A"), mk("B")],   # HyDE路：C第1 A第2 B第3
    }
    result = node_rrf(test_state)
    for i, c in enumerate(result["rrf_chunks"], 1):
        print(f"[{i}] {c['chunk_id']}  score={c['score']:.5f}")