import json
import sys
from pathlib import Path

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.nodes.node_item_name_recognition import node_item_name_recognition
from processor.import_processor.state import ImportGraphState
from utils.task_utils import add_running_task, add_done_task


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
    #TODO 1.添加节点到运行时列表
    add_running_task(state.get("task_id"),"node_bge_embedding")
    #TODO 2.从状态中读取数据并进行校验
    @step_log("step_1_validate_and_get_data")
    def step_1_validate_and_get_data(state):
    #从状态中获取chunks
        chunks=state.get("chunks")
            #判断状态中是否存在chunks
        if not chunks:
            #如果状态中不存在chunks，尝试从备份文件中读取
            md_path=state.get("md_path")
            if(not md_path) or (not Path(md_path).is_file()):#如果没有这个路径，或者不存在文件
                logger.error("状态中没有hcunks，同时也没有md_path或者文件不存在，也不能从磁盘读取到")
                raise FileNotFoundError("状态中没有chunks，同时也没有md_path或者文件不存在，也不能从磁盘读取到")
            #通过md_path获取存储chunks备份的json文件
            md_path_obj=Path(md_path)
            #获取备份文件对象
            json_path_obj=md_path_obj.with_name(md_path_obj.stem+".json")
            chunks=json.loads(json_path_obj.read_text(encoding='urf-8'))
    #TODO 3.调用bge-b3模型进行嵌入操作
    #TODO 4.更新状态
    #TODO 5.添加节点到已完成列表
    add_done_task(state.get("task_id"),"node_bge_embedding")
    return state


if __name__ == '__main__':
    """
    单元测试: 联合 (node_item_name_recognition) 
    """
    from utils.path_util import PROJECT_ROOT
    from processor.import_processor.nodes.node_document_split import node_document_split
    from processor.import_processor.nodes.node_md_img import node_md_img

    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径
    test_md_name = os.path.join(r"output\hak180产品安全手册", "hak180产品安全手册.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": "",
            "file_title": "hak180产品安全手册",
            "local_dir": os.path.join(PROJECT_ROOT, "output"),
        }

        logger.info("开始本地测试 - 完整流程")

        # 1. 执行图片处理节点
        result_state = node_md_img(test_state)
        logger.info(f"✅ 图片处理完成")

        # 2. 执行文档切分节点
        result_state = node_document_split(result_state)
        logger.info(f"✅ 文档切分完成，生成 {len(result_state.get('chunks', []))} 个chunks")

        # 3. 执行物品名称识别节点（当前节点）
        logger.info("\n=== 开始执行物品名称识别节点测试 ===")
        final_state = node_item_name_recognition(result_state)