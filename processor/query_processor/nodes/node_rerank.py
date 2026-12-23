import sys
from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_running_task, add_done_task
from utils.lm.rerank_utils import get_rerank_client
from common.logging.logger import logger, node_log, step_log
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt

RERANK_MAX_INPUT_TOKENS = 512       # 模型窗口
RERANK_SUMMARY_CHAR_RATIO = 1.3     # 教程的经验值
RERANK_MIN_SUMMARY_CHARS = 50       # 压缩后至少保留的字数

RERANK_MAX_TOP_K = 10    # 最多保留
RERANK_MIN_TOP_K = 3     # 最少保留
RERANK_GAP_ABS = 0.15    # 断崖阈值

def _count_tokens(text: str) -> int:
    tokenizer = get_rerank_client().tokenizer      # 复用打分模型自带的分词器
    return len(tokenizer.encode(text, add_special_tokens=False))


@step_log("step_3_fit_length")
def step_3_fit_length(query: str, docs: list[dict]) -> list[str]:
    """返回每篇文档"用来打分的文本"：太长就压缩，不长就原样"""
    budget = RERANK_MAX_INPUT_TOKENS - 4 - _count_tokens(query)
    texts = []
    for d in docs:
        text = d["content"]
        if _count_tokens(text) > budget:
            limit = max(int(budget / RERANK_SUMMARY_CHAR_RATIO), RERANK_MIN_SUMMARY_CHARS)
            try:
                prompt = load_prompt("rerank_text_refine", question=query, answer=text, limit=limit)
                text = (get_llm_client() | StrOutputParser()).invoke([HumanMessage(content=prompt)])
                logger.debug(f"超长文本已压缩，压缩后 {len(text)} 字")
            except Exception as e:
                logger.warning(f"压缩失败，改为硬截断: {e}")
                text = text[:limit]
        texts.append(text)
    return texts
@node_log("node_rerank")
def node_rerank(state):
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    query = step_1_get_query(state)
    docs = step_2_merge_docs(state)
    scored = step_3_rerank(query, docs)
    result = step_4_cliff_cutoff(scored)
    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    return {"reranked_docs": result}


@step_log("step_1_get_query")
def step_1_get_query(state: QueryGraphState) -> str:
    return state.get("rewritten_query") or state.get("original_query") or ""


@step_log("step_2_merge_docs")
def step_2_merge_docs(state: QueryGraphState) -> list[dict]:
    docs = []
    for d in (state.get("rrf_chunks") or []):
        content = (d.get("content") or "").strip()
        if content:
            docs.append({"content": content, "title": (d.get("title") or "").strip(),
                         "chunk_id": d.get("chunk_id"), "url": "", "source": "local"})
    for d in (state.get("web_search_docs") or []):
        content = (d.get("content") or d.get("snippet") or "").strip()
        if content:
            docs.append({"content": content, "title": (d.get("title") or "").strip(),
                         "chunk_id": None, "url": (d.get("url") or "").strip(), "source": "web"})
    logger.info(f"准备精排的文档数: {len(docs)}")
    return docs


@step_log("step_3_rerank")
def step_3_rerank(query: str, docs: list[dict]) -> list[dict]:
    if not docs:
        return []
    try:
        texts = step_3_fit_length(query, docs)            # 太长的先压缩
        pairs = [(query, t) for t in texts]               # 用压缩后的文本打分
        scores = get_rerank_client().compute_score(pairs, normalize=True)
        if isinstance(scores, (float, int)):              # 单文档时返回的是数字
            scores = [scores]
        scored = [{**d, "score": float(s)} for d, s in zip(docs, scores)]   # docs 里仍是原文
        return sorted(scored, key=lambda x: x["score"], reverse=True)
    except Exception as e:
        logger.exception(f"Rerank 失败，降级为原顺序: {e}")
        return [{**d, "score": None} for d in docs]

@step_log("step_4_cliff_cutoff")
def step_4_cliff_cutoff(docs: list[dict]) -> list[dict]:
    upper = min(RERANK_MAX_TOP_K, len(docs))
    lower = min(RERANK_MIN_TOP_K, upper)
    if upper <= 1:
        return docs[:upper]

    cut_off, max_gap = upper, 0.0
    for i in range(upper - 1):
        cur, nxt = docs[i].get("score"), docs[i + 1].get("score")
        if cur is None or nxt is None:
            continue
        gap = cur - nxt
        if gap >= RERANK_GAP_ABS and gap > max_gap:   # 找落差最大的位置
            max_gap, cut_off = gap, i + 1
            logger.info(f"位置{cut_off}出现断崖, gap={gap:.4f}")
    return docs[:max(cut_off, lower)]                  # 兜底：至少保留 lower 个
def _count_tokens(text: str) -> int:
    tokenizer = get_rerank_client().tokenizer      # 复用打分模型自带的分词器
    return len(tokenizer.encode(text, add_special_tokens=False))


@step_log("step_3_fit_length")
def step_3_fit_length(query: str, docs: list[dict]) -> list[str]:
    """返回每篇文档"用来打分的文本"：太长就压缩，不长就原样"""
    budget = RERANK_MAX_INPUT_TOKENS - 4 - _count_tokens(query)
    texts = []
    for d in docs:
        text = d["content"]
        if _count_tokens(text) > budget:
            limit = max(int(budget / RERANK_SUMMARY_CHAR_RATIO), RERANK_MIN_SUMMARY_CHARS)
            try:
                prompt = load_prompt("rerank_text_refine", question=query, answer=text, limit=limit)
                text = (get_llm_client() | StrOutputParser()).invoke([HumanMessage(content=prompt)])
                logger.debug(f"超长文本已压缩，压缩后 {len(text)} 字")
            except Exception as e:
                logger.warning(f"压缩失败，改为硬截断: {e}")
                text = text[:limit]
        texts.append(text)
    return texts
def _count_tokens(text: str) -> int:
    tokenizer = get_rerank_client().tokenizer      # 复用打分模型自带的分词器
    return len(tokenizer.encode(text, add_special_tokens=False))


@step_log("step_3_fit_length")
def step_3_fit_length(query: str, docs: list[dict]) -> list[str]:
    """返回每篇文档"用来打分的文本"：太长就压缩，不长就原样"""
    budget = RERANK_MAX_INPUT_TOKENS - 4 - _count_tokens(query)
    texts = []
    for d in docs:
        text = d["content"]
        if _count_tokens(text) > budget:
            limit = max(int(budget / RERANK_SUMMARY_CHAR_RATIO), RERANK_MIN_SUMMARY_CHARS)
            try:
                prompt = load_prompt("rerank_text_refine", question=query, answer=text, limit=limit)
                text = (get_llm_client() | StrOutputParser()).invoke([HumanMessage(content=prompt)])
                logger.debug(f"超长文本已压缩，压缩后 {len(text)} 字")
            except Exception as e:
                logger.warning(f"压缩失败，改为硬截断: {e}")
                text = text[:limit]
        texts.append(text)
    return texts
if __name__ == "__main__":
    mock_state = {

        "session_id": "test_rerank_001",
        "is_stream": False,
        "rewritten_query": "怎么测这块主板的短路问题？",
        "rrf_chunks": [
            {"chunk_id": "local_9", "title": "长文", "content": "万用表蜂鸣档可以测量主板短路。" * 120},
            {"chunk_id": "local_1", "title": "主板维修手册",
             "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"},
            {"chunk_id": "local_2", "title": "闲聊",
             "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"},
        ],
        "web_search_docs": [

            {"url": "https://example.com/repair", "title": "短路查修指南",
             "snippet": "主板通电前先打各主供电电感的对地阻值，阻值偏低就是短路。"},
            {"url": "https://example.com/news", "title": "科技新闻",
             "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"},
        ],
    }

    result = node_rerank(mock_state)
    for i, d in enumerate(result["reranked_docs"], 1):
        s = d["score"]
        s_str = f"{s:f}" if s is not None else "N/A"
        print(f"[{i}] .4score={s_str} | {d['source']:5} | {d['content'][:40]}")
