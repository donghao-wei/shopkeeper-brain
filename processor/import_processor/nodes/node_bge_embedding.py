import json
import os
from pathlib import Path
from utils.lm.embedding_utils import generate_embeddings
from dotenv import load_dotenv

from common.logging.logger import logger, node_log, step_log

from processor.import_processor.state import ImportGraphState
from utils.task_utils import add_running_task, add_done_task
EMBEDDING_BATCH_SIZE = 5

@node_log("node_bge_embedding")
def node_bge_embedding(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 向量化 (node_bge_embedding)
    为什么叫这个名字: 使用 BGE-M3 模型将文本转换为向量 (Embedding)。
    未来要实现:
    1. 加载 BGE-M3 模型。
    2. 对每个 Chunk 的文本进行 Dense (稠密) 和 Sparse (稀疏) 向量化。
    3. 准备好写入 Milvus 的数据格式。
    """
    #日志和任务队列处理
    add_running_task(state["task_id"],"node_bge_embedding")
    #1.获取并校验参数[如果chunks->备份文件读取->item_name]
    chunks=step_1_validate_and_get_data(state)
    # 2. 批量给chunks的content生成向量
    step_2_batch_generate_vector(chunks)
    # 3. 更新state
    state['embeddings_content'] = chunks
    add_done_task(state['task_id'], "node_bge_embedding")
    return state
    #TODO 2.从状态中读取数据并进行校验
@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state):
    # 从状态中获取chunks
    chunks = state.get("chunks")

    # 如果状态中没有获取到chunks   从本地备份文件中读取数据
    if not chunks:
        # 从状态中获取md_path
        md_path = state.get("md_path")
        if (not md_path) or (not Path(md_path).is_file()):
            logger.error("状态中没有chunks，同时也没有md_path或者文件不存在，也不能从磁盘读取到")
            raise FileNotFoundError("状态中没有chunks，同时也没有md_path或者文件不存在，也不能从磁盘读取到")

        # 通过md_path获取存储chunks备份的json文件
        md_path_obj = Path(md_path)
        json_obj_path = md_path_obj.with_name(md_path_obj.stem + ".json")
        if not json_obj_path.is_file():
            logger.error(f"{json_obj_path}不存在或者不是文件")
            raise FileNotFoundError(f"{json_obj_path}不存在或者不是文件")

        # 从磁盘备份中读取数据
        chunks = json.loads(json_obj_path.read_text(encoding="utf-8"))
        logger.warning("从备份文件中读取chunks成功")
        for chunk in chunks:
            chunk["item_name"] = state.get("item_name")
        state["chunks"] = chunks

    return chunks
    #TODO 3.调用bge-b3模型进行嵌入操作
@step_log("step_2_batch_generate_vector")
def step_2_batch_generate_vector(chunks):
    """
        给chunk的主体(item_name)_内容生成向量化数据
    :param chunks:    [{"file_title":xx,"parent_title":xx,"title":xx,"part":xx,"content":xx,"item_name":xx},{},{}]
    :return:          [{"file_title":xx,"parent_title":xx,"title":xx,"part":xx,"content":xx,"item_name":xx,
                        "dense_vector":xx,"sparse_vector":xx},{},{}]
    # 方式1:这种方式不好，   对于bgem3-embedding模型，上下文窗口限制大小是8192token，注意：是每一条数据不能超过8192,不是整个列表
    # 这种方式是将列表中所有内容都遍历出来，拼接字符串，得到一个大的列表content_list，这个列表是在内存中的，如果数据过大，会给内存带来压力
    content_list:list[str] = [chunk.get("item_name") + "_"  + chunk.get("content") for chunk in chunks]
    # result: {"dense":[[],[]],"sparse":[{},{}]}
    result = generate_embeddings(content_list)
    for index,chunk in enumerate(chunks):
        chunk["dense_vector"] = result.get("dense")[index]
        chunk["sparse_vector"] = result.get("sparse")[index]
    # 方式2：这种方式也不好，  模型调用过于频繁
    for chunk in chunks:
        result = generate_embeddings([chunk.get("item_name" + "_" + chunk.get("content"))])
        dense_vector = result.get("dense")[0]
        sparse_vector = result.get("sparse")[0]
        chunk["dense_vector"] = dense_vector
        chunk["sparse_vector"] = sparse_vector
    """

    # 方式3：通过攒批的方式  对chunk数据进行处理
    # [<0,1,2,3,4>,<5,6,7,8,9>,<10,11,12,13,14>,<15,16..>]
    for i in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        current_chunks = chunks[i: i + EMBEDDING_BATCH_SIZE]
        content_list: list[str] = [chunk.get("item_name") + "_" + chunk.get("content") for chunk in current_chunks]
        # 对当前批次数据进行向量化处理

        result = generate_embeddings(content_list)
        for index, chunk in enumerate(current_chunks):
            chunk["dense_vector"] = result.get("dense")[index]
            chunk["sparse_vector"] = result.get("sparse")[index]

    logger.success(f"已为{len(chunks)}个切片生成向量")
if __name__ == '__main__':
    # 加载环境变量：定位项目根目录下的.env，读取模型路径/设备等配置
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    load_dotenv(os.path.join(project_root, ".env"))

    # 构造模拟测试状态：模拟上游节点输出的chunks数据，贴合真实业务场景
    test_state = ImportGraphState({
        "task_id": "test_task_embedding_001",  # 测试任务ID
        "chunks": [  # 模拟带item_name的文本切片（上游商品名称识别节点产出）
            {
                "content": "这是一个测试文档的内容，用于验证向量化是否成功。",
                "title": "测试文档标题",
                "item_name": "测试项目",
                "file_title": "测试文件.pdf",
            },
            {
                "content": "这是第二个测试文档的内容，用于验证批量处理逻辑。",
                "title": "测试文档标题2",
                "item_name": "测试项目",
                "file_title": "测试文件.pdf"
            }
        ]
    })

    # 执行本地测试
    logger.info("=== BGE-M3向量化节点本地单元测试启动 ===")
    try:
        # 调用核心节点函数
        result_state = node_bge_embedding(test_state)
        # 提取测试结果
        result_chunks = result_state.get("chunks", [])

        # 打印测试结果统计
        logger.info(f"=== 向量化节点本地测试完成 ===")
        logger.info(f"测试任务ID：{test_state.get('task_id')}")
        logger.info(f"待处理切片数：2 | 实际处理切片数：{len(result_chunks)}")
        logger.info(f"返回的结果:{result_chunks}")


    except Exception as e:
        logger.error(f"=== 向量化节点本地测试失败 ===" f"错误原因：{str(e)}", exc_info=True)
        # 新手友好提示：给出核心排查方向
        logger.warning("排查提示：请检查BGE-M3模型路径、显存是否充足、环境变量配置是否正确")
        for c in result_chunks:
            print(len(c["dense_vector"]), len(c["sparse_vector"]))
