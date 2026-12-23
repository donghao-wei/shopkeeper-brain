import sys
import json
import asyncio
from agents.mcp import MCPServerStreamableHttp
from common.config.bailian_mcp_config import mcp_config
from utils.task_utils import add_running_task, add_done_task
from common.logging.logger import logger, node_log, step_log
WEB_SEARCH_COUNT = 5     # 返回网页条数，太多会把本地结果挤出最终 TopN
MCP_TIMEOUT = 30         # 请求超时（秒）


@node_log("node_web_search_mcp")
def node_web_search_mcp(state):
    """节点功能：联网搜索，补充本地知识库之外的信息"""
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    docs = []
    try:
        query = step_1_validate_and_get_data(state)
        result = step_2_call_mcp(query)
        docs = step_3_parse_result(result)
    except Exception as e:
        # 联网只是补充，失败了不能拖垮整条链，降级为空结果
        logger.exception(f"联网搜索失败，降级为空结果: {e}")
    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    return {"web_search_docs": docs}


@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state):
    query = state.get("rewritten_query")
    if not query:
        raise ValueError("rewritten_query 为空，无法联网搜索")
    return query


@step_log("step_2_call_mcp")
def step_2_call_mcp(query: str):
    # 同步 → 异步的桥：临时开一个事件循环，把异步调用跑完
    return asyncio.run(_call_mcp_tool(query))


async def _call_mcp_tool(query: str):
    server = MCPServerStreamableHttp(
        name="bailian_search_mcp",
        params={
            "url": mcp_config.mcp_base_url,
            "headers": {"Authorization": f"Bearer {mcp_config.api_key}"},
            "timeout": MCP_TIMEOUT,
        },
        cache_tools_list=True,
        max_retry_attempts=2,
    )
    await server.connect()#1.连上百炼的联网服务
    try:
        return await server.call_tool(#喊一声：帮我搜这个问题，要5条
            tool_name="bailian_web_search",
            arguments={"query": query, "count": WEB_SEARCH_COUNT},
        )
    finally:
        await server.cleanup()      # 不管成功失败，都要释放连接


@step_log("step_3_parse_result")
def step_3_parse_result(result) -> list[dict]:
    text = result.content[0].text
    pages = json.loads(text).get("pages", [])
    docs = []
    for p in pages:
        snippet = (p.get("snippet") or "").strip()
        if not snippet:                       # 没有摘要的结果没用，丢掉
            continue
        docs.append({
            "title": (p.get("title") or "").strip(),
            "url": (p.get("url") or "").strip(),
            "snippet": snippet,
        })
    logger.info(f"联网搜索得到有效网页数: {len(docs)}")
    return docs


if __name__ == "__main__":
    test_state = {
        "session_id": "test_web_001",
        "is_stream": False,
        "rewritten_query": "万用表蜂鸣档怎么测主板短路",
    }
    result_state = node_web_search_mcp(test_state)
    docs = result_state["web_search_docs"]
    print(f"\n>>> 得到 {len(docs)} 条网页结果")
    for i, d in enumerate(docs, 1):
        print(f"[{i}] {d['title']}\n    {d['url']}\n    {d['snippet'][:60]}...")