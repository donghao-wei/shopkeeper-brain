import json

from processor.query_processor.main_graph import query_app
from processor.query_processor.state import create_query_default_state
from common.logging.logger import logger

logger.info("===== 开始测试 =====")

initial_state = create_query_default_state(session_id="test_001",
        original_query="华为P60怎么样?")
final_state = None

# 只输出更最终的状态值（字典形式），不包含节点名称、执行日志、元数据等额外信息  stream_mode默认为updates
for event in query_app.stream(initial_state):
    for key, value in event.items():
        logger.success(f"节点: {key}")
        final_state = value

# 格式化输出最终状态
logger.info(f"最终状态: {json.dumps(final_state, indent=4, ensure_ascii=False)}")

logger.info("图结构:")
# uv add grandalf
query_app.get_graph().print_ascii()

logger.info("===== 测试结束 =====")
"""
执行流程
node_item_name_confirm(确认商品)
用户问华为P60怎么样会确认商品，先搞清楚用户问的商品 ，后面真实现了，它会拿用户问题去Milvus得kb_item_names集合里搜索
商品不明确或查无此品:state里已经有现成的answer直接跳到node_answer_output
node_search_embedding：用问题直接做稠密+稀疏混合检索
node_search_embedding_hyde 先让LLM编一个理想答案，再用它去检索
node_web_search_mcp 联网搜索，补充实时信息
node_rrf(融合)
三条线回合到这里，叫扇入，RRF只看排名不看分数，把多路结果合并去重，让多个榜单都靠前的文档排前面
node_rerank(精排)
用BGE_rerank把问题和每个候选文档拼接起来细读打分，只保留最相关得到Top—k，去掉凑数的
node_answer_output(生成并输出)
把问题，历史对话，精选文档拼成提示词，让大模型生成答案，并通过SSE一个字一个字推给前端

"""