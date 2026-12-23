import sys

from common.config.milvus_config import milvus_config
from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_running_task, add_done_task
from utils.lm.embedding_utils import generate_embeddings
from utils.clients.milvus_utils import create_hybrid_search_requests, hybrid_search, get_milvus_client
from common.logging.logger import logger, node_log, step_log
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

@node_log("node_search_embedding")
def node_search_embedding(state):
    """
    节点功能：进行向量内容检索
    """
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))#告诉前端"我开始了"(进度面板就靠他)

    # 1. 获取并校验参数(state) item_names = [] , rewritten_query
    item_names, rewritten_query = step_1_validate_and_get_data(state)#取参数
    # 2. 向量数据库混合检索(item_names/rewritten_query) -> [{id / distance / entity}]
    # [0] -> [{id:x,distance:x,entity:{}}]
    real_response: list[dict] = step_2_select_chunks_in_milvus(item_names, rewritten_query)#去搜
    # 3. 查询结果处理进行格式化 [{}]
    embedding_chunks = step_3_after_deal_milvus_result(real_response)#整理格式

    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))#告诉前端我完成了
    return {
        "embedding_chunks":embedding_chunks
    }

@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state: QueryGraphState):#取参数
    # 1. 获取数据
    item_names: list[str] = state.get("item_names", [])
    rewritten_query: str = state.get("rewritten_query")

    # 2. 参数校验：空则打警告，返回空，Graph继续往下跑
    if (not item_names) or (not rewritten_query):
        logger.warning(f"item_names或者rewritten_query为空，item_names={item_names}, rewritten_query={rewritten_query}")
        raise ValueError(f"item_names或者rewritten_query为空,业务无法继续,提前终止!")
    return item_names, rewritten_query

@step_log("step_2_select_chunks_in_milvus")
def step_2_select_chunks_in_milvus(item_names: list[str], rewritten_query: str):
    """向量检索，返回milvus原始检索结果"""
    # 1. 生成稠密、稀疏向量 BGE‑M3
    embeddings = generate_embeddings([rewritten_query])
    dense_vec = embeddings.get("dense")[0]
    sparse_vec = embeddings.get("sparse")[0]

    # 2. 构造Milvus过滤表达式
    expr = f"item_name in {item_names}"
    logger.info(f"milvus filter expr: {expr}")

    # 3. 构建混合检索请求
    reqs = create_hybrid_search_requests(
        dense_vector=dense_vec,
        sparse_vector=sparse_vec,
        expr=expr,
        limit= 5
    )

    # 4. 读取集合名环境变量
    collection_name = milvus_config.chunks_collection

    # 5. 获取milvus客户端执行检索
    client = get_milvus_client()
    response = hybrid_search(
        client=client,
        collection_name=collection_name,#取kb_chunks_v1
        reqs=reqs,
        ranker_weights=(0.5, 0.5),#俩路各一半
        limit=5,#最后留5条
        norm_score=True,#先统一分数尺度再加权
        output_fields=[
            "chunk_id",
            "file_title",
            "item_name",
            "title",
            "parent_title",
            "part",
            "content"
        ]#要带回哪些字段
    )

    if not response:
        return []
    return response[0]

@step_log("step_3_after_deal_milvus_result")
def step_3_after_deal_milvus_result(real_response):
    embedding_chunks:list[dict] = []

    if real_response:
        for item in real_response:
            chunk = item.get("entity")#取出真正的内容字段
            chunk["score"] = item.get("distance")#把总分也放进去
            chunk["type"] = "milvus"#打个标签:这条来自向量检索
            embedding_chunks.append(chunk)
    logger.info(f"完成了问题向量检索!检索的数量:{len(embedding_chunks)}")
    return embedding_chunks
if __name__ == "__main__":
    # 模拟测试数据，注意：虽然函数注解是QueryGraphState，测试直接传dict也可以
    test_state = {
        "session_id": "test_search_embedding_001",
        "rewritten_query": "HAK 180 烫金机结构图",  # 模拟改写后的查询
        "item_names": ["HAK 180 烫金机"],              # 模拟已确认的商品名
        "is_stream": False
    }

    print("\n>>> 开始测试 node_search_embedding 节点...")
    try:
        # 执行节点函数
        result = node_search_embedding(test_state)
        logger.info(f"检索结果汇总：{result}")
        # 验证结果
        chunks = result.get("embedding_chunks", [])
        print(f"\n>>> 测试完成！检索到 {len(chunks)} 条结果")

        if chunks:
            print("\n>>> Top 1 结果详情:")
            top1 = chunks[0]
            # 【扁平化业务字段，不再读取entity嵌套】
            print(f"chunk_id: {top1.get('chunk_id')}")
            print(f"score(相似度): {top1.get('score')}")
            print(f"type: {top1.get('type')}")
            print(f"Item Name: {top1.get('item_name')}")
            print(f"file_title: {top1.get('file_title')}")
            print(f"Content: {top1.get('content', '')}")
        else:
            print("\n>>> 警告：未检索到任何结果，请检查：")
            print("   1.Milvus集合是否存在对应item_name='HAK 180 烫金机'的数据")
            print("   2.环境变量 CHUNKS_COLLECTION 是否配置正确")
            print("   3.filter expr表达式日志，确认过滤条件是否符合预期")

    except Exception as e:
        logger.error(f"测试运行失败: {e}", exc_info=True)