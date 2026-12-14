import os

from langchain_core.messages import SystemMessage, HumanMessage
from pymilvus import DataType

from common.config.milvus_config import milvus_config
from utils.clients.milvus_utils import get_milvus_client
from utils.lm.embedding_utils import get_bge_m3_ef
from utils.lm.lm_utils import get_llm_client
from common.config.lm_config import lm_config
from common.logging.logger import node_log, step_log,logger
from processor.import_processor.state import ImportGraphState
from utils.task_utils import add_done_task

ITEM_NAME_CHUNK_K = 5          # 最多取前几个切片
ITEM_NAME_CHUNK_SIZE = 1000    # 拼出来的材料，总字数上限
ITEM_NAME_SYSTEM_PROMPT = "你是商品识别专家，只输出商品名称字符串。"

ITEM_NAME_USER_PROMPT_TEMPLATE = """
请从以下信息中识别出商品名称与型号：
文件名：{file_title}

正文切片（用于辅助识别）：
{context}

要求：
1. 返回内容为字符串形式，最好是带品牌、型号和名称的完整商品名称；
2. 返回结果应该只包含商品名称，不要添加任何解释或其他内容；
3. 如果无法识别商品名称，请返回 UNKNOWN。
"""


# TODO 1. 添加节点到运行时列表
@step_log("step_2_build_context")
def step_2_build_context(chunks:list,k:int,size:int)->str:
    total=0#已经装了多少个字
    final_context=[]#装好的材料
    for index,chunk in enumerate(chunks[:k]):  #只看前k块
        if not isinstance(chunk,dict):#不是字典跳过#用isinstance(东西，类型)来判断这个东西是不是这个类型
            continue
        context=f"【切片】-{index}-{chunk.get('content')}"#取这一块的正文
        if total+len(context)>size:#加进入会超过上限就不加了阶段
            break
        total+=len(context)#累加字数
        final_context.append(context)#装进去
    return "\n".join(final_context)
# TODO 2. 从状态中获取数据并进行校验
def step_1_validate_get_data(state):
    file_title=state.get("file_title")#文件标题，在state里叫什么
    chunks=state.get("chunks")#上一节切好的块，在state里叫什么
    if not file_title: #标题为空
        raise ValueError("file_title为空，无法识别商品名")
    if not chunks or not isinstance(chunks,list):#chunks位空，或者不是列表
        raise ValueError("chunks 为空或不是列表，无法识别商品名")
    return file_title,chunks
# TODO 3. 调用模型识别item_name
@step_log("step_3_recognize_item_name")
def step_3_recognize_item_name(file_title:str,context:str)->str:
    try:
        llm=get_llm_client(model=lm_config.llm_model)#文字模型
        user_prompt=ITEM_NAME_USER_PROMPT_TEMPLATE.format(
            file_title=file_title,#填空位置1
            context=context,
        )
        response=llm.invoke([
            SystemMessage(content=ITEM_NAME_SYSTEM_PROMPT),#系统角色
            HumanMessage(content=user_prompt),#用户问题
        ])
        item_name=response.content.strip() #模型回复的文字去掉俩头的空白
        if not item_name or item_name=='UNKNOWN':   #空或者LLM说认不出来
            logger.info(f"LLM 未识别出商品名，降级使用标题:{file_title}")
            return file_title
        logger.info(f"LLM 提取到商品名：{item_name}")
        return item_name
    except Exception as e:
        logger.error(f"LLM 调用失败，降级使用标题：{file_title},异常:{e}")
        return file_title

# TODO 4. 回调数据 给chunk添加item_name
@step_log("step_4_embedding_item_name")
def step_4_embedding_item_name(item_name:str)->tuple[list | None ,dict | None]:
    """
    将商品名和文件交给BGE-M3向量模型交出稠密向量和稀疏向量
    :param item_name:
    :return:
    """
    try:
        bge_m3=get_bge_m3_ef() #拿到BGE-M3模型
        result=bge_m3.encode_documents([item_name])#注意参数时列表，里面放的是商品名
        dense_vector=result["dense"][0].tolist() #numpy数组->普通列表，把文字变量向量，
        sparse=result["sparse"]#取稠密向量
        start=sparse.indptr[0]#第0行数据的起止位置
        end=sparse.indptr[1]#
        token_ids=sparse.indices[start:end].tolist()#词编号(钥匙)，取10个词的编号
        weights=sparse.data[start:end].tolist()#权重(值)，取10个词的权重
        sparse_vector=dict(zip(token_ids,weights))#俩个列表拼成字典
        return dense_vector,sparse_vector
    except Exception as e:
        logger.error(f"商品名[{item_name}]向量化失败:{e}")
        return None,None#出错时兜底

# TODO 5. 提前在向量数据库milvus中创建集合
def _create_item_name_collection(collection_name:str,milvus_client)->None:
    #先定义表结构
    # ① 先定"表结构"
    schema = milvus_client.create_schema()
    #PK:主键，auto_id=TRUE自动生成，不用自己给
    #file_title,item_name 文件标题，商品名，普通名字
    #dense_vector,sparse_vector 俩个向量
    schema.add_field(field_name="pk", datatype=DataType.VARCHAR,#pk主键吗Milvus自动生成，不用自己给
                     is_primary=True, auto_id=True, max_length=100)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)#文件标题，文字最长65535个字符
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535)#商品名
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)#稠密向量，1024个小数
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)#稀疏向量，不用写维度
    #在定义索引
    index_params=milvus_client.prepare_index_params()
    index_params.add_index(field_name="dense_vector"#给哪个字段建索引(必须写)
                           ,index_name="dense_vector_index",#索引的名字
                           index_type="AUTOINDEX",#算法，自动选
                           metric_type="COSINE")#怎么算"相似"用余弦相似度,靠方向比语义，不在乎长度
    index_params.add_index(field_name="sparse_vector", index_name="sparse_vector_index",
                           index_type="SPARSE_INVERTED_INDEX"#倒排索引
                           , metric_type="IP")#内积，共同的词越多，权重越大，分数越高
    #3创建集合
    milvus_client.create_collection(collection_name=collection_name,#叫什么
                                    schema=schema,#什么结构
                                    index_params=index_params)#什么索引，意思是已经放入内容，可以直搜索引
    logger.info(f"集合{collection_name}创建成功并构建了索引")

# TODO 6. 想集合添加数据
@step_log("step_5_insert_milvus")
def step_5_insert_milvus(file_title:str,item_name:str,
                         dense_vector,sparse_vector)->None:
    #向量为空就跳过，不用去连Milvus
    if not dense_vector or not sparse_vector:
        logger.error(f"商品名[{item_name}]的向量不完整，跳过入库")
        return
    #拿Milvus 客户端
    try:
        milvus_client=get_milvus_client()
    except Exception as e:
        logger.error(f"Milvus 客户端获取失败：{e}")
        return
    if milvus_client is None:
        logger.error("Milvus 客户端为空(连接失败)，跳过入库")
        return
    #建集合（没有才建）+插入ITEM_NAME_COLLECTION=kb_item_names_v1
    try:
        collection_name=milvus_config.item_name_collection   #集合名
        if not milvus_client.has_collection(collection_name):#集合是否存在，第一次集合不存在->创建->插入，以后每次，集合存在，跳过创建直接插入
            _create_item_name_collection(collection_name,milvus_client)
        #无论集合创没创建都要插入
        data={#必须和集合里的字段名完全一致
            "file_title": file_title,
            "item_name": item_name,
            "dense_vector": dense_vector,
            "sparse_vector": sparse_vector,
        }
        milvus_client.delete(
            collection_name=collection_name,
            filter=f'file_title == "{file_title}"',
        )
        result=milvus_client.insert(collection_name=collection_name,data=[data])#一次可以插入多条
        logger.info(f"已保存到Milvus，ID{result['ids'][0]}")#插入后返回主键
    except Exception as e:
        logger.error(f"Milvus 数据操作失败:{e}")


# TODO 7.更新状态回填
@step_log("step_6_fill_item_name")
def step_6_fill_item_name(item_name: str, state: ImportGraphState, chunks: list) -> None:
    for chunk in chunks:
        chunk["item_name"] = item_name  # 每一块都加上商品名，字段名叫什么？
    state["item_name"] = item_name  # state 里也记一份，字段名叫什么？


# TODO 8. 添加节点到已完成列表

@node_log("node_item_name_recognition")
def node_item_name_recognition(state: ImportGraphState) -> ImportGraphState:
    file_title, chunks = step_1_validate_get_data(state)
    context = step_2_build_context(chunks, ITEM_NAME_CHUNK_K, ITEM_NAME_CHUNK_SIZE)
    item_name=step_3_recognize_item_name(file_title,context)
    dense_vector, sparse_vector = step_4_embedding_item_name(item_name)
    step_5_insert_milvus(file_title, item_name, dense_vector, sparse_vector)
    step_6_fill_item_name(item_name, state, chunks)
    add_done_task(state.get("task_id"), "node_item_name_recognition")
    return state
    # """
    # 节点: 主体识别 (node_item_name_recognition)
    # 为什么叫这个名字: 识别文档核心描述的物品/商品名称 (Item Name)。
    # 未来要实现:
    # 1. 取文档前几段内容。
    # 2. 调用 LLM 识别这篇文档讲的是什么东西 (如: "Fluke 17B+ 万用表")。
    # 3. 存入 state["item_name"] 用于后续数据幂等性清理。
    # """
    #
import json
if __name__ == '__main__':
    from utils.path_util import PROJECT_ROOT

    test_state = {
        "task_id": "test_item_name_001",
        "file_title": "huawei",
        "md_path": "",
        "chunks": [
            {"title": "pro", "parent_title": "产品简介",
             "content": "华为 Mate60 Pro 是华为公司 2023 年发布的旗舰智能手机，搭载麒麟 9000S 芯片。"},
            {"title": "cam", "parent_title": "拍照功能",
             "content": "后置 5000 万像素超光变摄像头，支持 5 倍光学变焦。"},
        ],
        "item_name": "",
    }
    out = node_item_name_recognition(test_state)
    logger.info(f"item_name = {out.get('item_name')}")
    logger.info(f"chunk 回填 = {[c.get('item_name') for c in out.get('chunks', [])]}")
