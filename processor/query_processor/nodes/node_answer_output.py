import re
import sys

from common.logging.logger import node_log, logger, step_log
from utils.lm.lm_utils import get_llm_client
from utils.clients.mongo_history_utils import save_chat_message, get_recent_messages
from utils.task_utils import add_done_task, add_running_task
from utils.sse_utils import push_to_session, SSEEvent
from utils.load_prompt import load_prompt

MAX_CONTEXT_CHARS = 12000     # 塞给大模型的参考资料上限（字数）
NO_RESULT_ANSWER = "抱歉，没有在知识库和网络上找到与你问题相关的资料，请换个问法再试试。"
IMG_PATTERN = re.compile(r"!\[.*?\]\((.*?)\)")    # 匹配 markdown 图片 ![](url)


@node_log("node_answer_output")
def node_answer_output(state):
    """节点功能：生成最终回答（支持流式/非流式），并保存历史"""
    sid = state["session_id"]
    is_stream = state.get("is_stream", False)
    add_running_task(sid, sys._getframe().f_code.co_name, is_stream)

    answer = state.get("answer")                  # 上游可能已经给了现成答案
    image_urls = state.get("image_urls") or []

    if not answer:                                # 没有现成答案，才自己生成
        docs = state.get("reranked_docs") or []
        if not docs:
            answer = NO_RESULT_ANSWER
        else:
            history = step_1_get_history(sid, state.get("original_query"))
            prompt = step_2_create_prompt(
                docs, history,
                state.get("item_names") or [],
                state.get("rewritten_query") or state.get("original_query", ""))
            answer = step_3_call_llm(prompt, is_stream, sid)
            image_urls = step_4_extract_images(docs)

    step_5_save_message(state, answer, image_urls)
    add_done_task(sid, sys._getframe().f_code.co_name, is_stream)
    return {"answer": answer, "image_urls": image_urls}


@step_log("step_1_get_history")
def step_1_get_history(session_id: str, original_query: str) -> list[dict]:
    history = get_recent_messages(session_id=session_id, limit=10)
    history = [h for h in history if h.get("item_names")]          # 只留有商品名的有效记录
    # 本轮用户提问已被上一个节点存进历史，去掉，避免重复
    if history and history[-1].get("role") == "user" and history[-1].get("text") == original_query:
        history = history[:-1]
    return history


@step_log("step_2_create_prompt")
def step_2_create_prompt(docs, history, item_names, question) -> str:
    # 1. 参考资料：逐条编号，贴上来源标签，超过上限就停
    parts, total = [], 0
    for i, doc in enumerate(docs, 1):
        source = "联网搜索" if doc.get("source") == "web" else "本地知识库"
        score = doc.get("score")
        score_str = f"{score:.2f}" if isinstance(score, (int, float)) else "N/A"
        part = f"[{i}] 标题:{doc.get('title')},来源:{source},置信度:{score_str},内容:{doc.get('content')}"
        if total + len(part) > MAX_CONTEXT_CHARS:
            break
        parts.append(part)
        total += len(part)
    context = "\n".join(parts)

    # 2. 历史对话（助手的回答只留前 50 字，避免稀释重点）
    lines = []
    for i, h in enumerate(history, 1):
        names = ",".join(h.get("item_names") or [])
        if h.get("role") == "user":
            lines.append(f"编号:{i},用户提问:{h.get('text')},重写后:{h.get('rewritten_query')},商品:{names}")
        else:
            lines.append(f"编号:{i},助手回答:{(h.get('text') or '')[:50]},商品:{names}")
    history_text = "\n".join(lines) if lines else "没有有效的历史聊天记录!"

    return load_prompt("answer_out", context=context, history=history_text,
                       item_names=",".join(item_names), question=question)


@step_log("step_3_call_llm")
def step_3_call_llm(prompt: str, is_stream: bool, session_id: str) -> str:
    llm = get_llm_client()
    if not is_stream:
        return llm.invoke(prompt).content
    answer = ""
    for chunk in llm.stream(prompt):              # 边生成边推给前端
        piece = chunk.content
        if not piece:
            continue
        push_to_session(session_id=session_id, event=SSEEvent.DELTA, data={"delta": piece})
        answer += piece
    return answer


@step_log("step_4_extract_images")
def step_4_extract_images(docs) -> list[str]:
    """图片从参考资料里提取，不依赖大模型输出（大模型可能编造链接）"""
    urls = []
    for d in docs:
        url = d.get("url") or ""
        if url.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".svg")):
            urls.append(url)
        urls.extend(IMG_PATTERN.findall(d.get("content") or ""))
    urls = list(dict.fromkeys(urls))              # 去重并保持顺序
    logger.info(f"提取到图片 {len(urls)} 张")
    return urls


@step_log("step_5_save_message")
def step_5_save_message(state, answer: str, image_urls: list[str]):
    save_chat_message(
        session_id=state["session_id"],
        role="assistant",
        text=answer,
        rewritten_query=state.get("rewritten_query") or "",
        item_names=state.get("item_names") or [],
        image_urls=image_urls,
    )


if __name__ == "__main__":
    mock_state = {
        "session_id": "test_answer_001",
        "is_stream": False,
        "original_query": "HAK 180 烫金机怎么操作？",
        "rewritten_query": "HAK 180 烫金机的具体操作步骤和面板设置方法",
        "item_names": ["HAK 180 烫金机"],
        "reranked_docs": [{
            "chunk_id": "local_101", "source": "local", "score": 0.95,
            "title": "HAK 180 烫金机操作手册",
            "content": "HAK 180 烫金机的操作面板位于机器正前方。布局如下：\n"
                       "![操作面板布局图](http://local-server/images/panel_view.jpg)",
        }],
    }
    result = node_answer_output(mock_state)
    print("\n答案:", result["answer"])
    print("图片:", result["image_urls"])