import sys
from lib2to3.pgen2.grammar import line
from pathlib import Path
from typing import re, Any

from sympy.codegen.ast import continue_

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.task_utils import add_running_task

@step_log
def step_1_validate_get_data(state):
    # 从状态中获取md_content
    md_content = state.get("md_content")
    # 从状态中获取md_path
    md_path=state.get("md_path")
    #从状态中获取file_title
    file_title=state.get("file_title")
    #判断状态中是否存在md_content
    if not md_content:
        if (not md_path) or (not Path(md_path).is_file()):
            logger.error(f"md_content内容为空,md_path也为空或者没有对应的文件，业务无法继续，提前终止！")
            raise ValueError(f"md_content内容为空，md_path也为空或者没有对应的文件，业务无法继续，提前终止!")
        #如果md_path存在，从文件中读取数据
        md_content=Path(md_path).read_text(encoding="utf-8")
        state["md_content"]=md_content
        #为了后续

@step_log("step_2_split_document_by_title")
def step_2_plit_document_by_title(md_content,gile_title):
    """
    按照标题对md文件内容进行切分---保语义
    :param md_content:
    :param gile_title:
    :return:
    """
    #定义一个列表用于接收返回的数据
    chunks:list[dict[str,Any]]=[]
    #用于存储当前激活的标题
    current_title:str=None
    #用于存储正文数据的缓存区
    current_content_lines:list[str]=[]
    #用于存储孤儿数据的缓存区
    orphan_lines:list[str]=[]
    #标记为用于标记是不是代码块
    is_code:bool=False
    #标题找 用于存储标题
    heading_stack:list[str]=[]
    #用于匹配标题的正则
    title_rep=re.compile(r"^#{1,6}\s.+")
    #md文件按照换行切分后的结果
    #document_lines=md_content.splitlines()
    #对md中的每行数据进行遍历
        #去除前后空格
    for line in document_lines:
        line_strip=line.strip()
        if not line_strip:
            #跳过空行
            continue
        #判断是不是代码块标记 """或者~~~
        if line_strip.startswith("~~~") or line_strip.startswith("```"):
            #标记位取反 对应代码块的进入以及退出俩种状态
            is_code=not is_code
            if not current_title:
                orphan_lines.append(line_strip)
            else:
                current_content_lines.append(line_strip)
            continue
        #代码块的处理
        if is_code:
            if not current_title:
                orphan_lines.append(line)
            else:
                current_content_lines.append(line_strip)
            continue
        #判断当前行是标题还是正文
        if title_rep.match(line_strip):
            #标题的处理
            #判断是不是需要进行结算的操作
            if current_title and current_content_lines>0:
                #判断是否是孤儿数据
                if len(orphan_lines)>0:
                    current_content_lines=orphan_lines+current_content_lines
                    #清空孤儿缓冲区数据
                    orphan_lines=[]
                    full_content=current_title+"\n"+"\n".join(current_content_lines)
                    chunks.append({
                        "file_title":file_title,
                        "title":current_title,
                        "content":full_content
                    }
                    )
                    # 清空正文缓冲区数据
                    current_content_lines = []
                #维护标题找标题
                #获取标题层级
                heading_level=len(line_strip)-len(line_strip.lstrip("#"))
                #考虑跳级的处理
                while len(heading_stack)<heading_level:
                    #如果当前栈中元素个数<层级  用None进行占位
                    heading_stack.append(None)
                    # 缩级的处理
                    heading_stack = heading_stack[:heading_level]
                    #对栈中的标题进行修改
                heading_stack[heading_level-1]=line_strip
                current_title = "_".join([h for h in heading_stack])

        else:
            #正文的处理
            if is_code:
                if not current_title:
                    orphan_lines.append(line)
                else:
                    current_content_lines.append(line_strip)
                continue
    if current_title and (len(current_content_lines)>0):



    return chunks




@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:

    """
    节点: 文档切分 (node_document_split)
    为什么叫这个名字: 将长文档切分成小的 Chunks (切片) 以便检索。
    未来要实现:
    1. 基于 Markdown 标题层级进行递归切分。
    2. 对过长的段落进行二次切分。
    3. 生成包含 Metadata (标题路径) 的 Chunk 列表。
    """
    #TODO 1.添加节点到运行时列表
    add_running_task(state.get("task_id"),"node_document_split")
    # TODO 2.从状态中获取数据并进行校验
    md_cotent,file_title,md_path=step_1_validate_get_data(state)
    # TODO 3.按照标题进行切分--保语义
    chunks:list[dict[str,Any]]=step_2_plit_document_by_title("md_document_split")
    # TODO 4.精细化切分--保长度 有重叠
    # TODO 5.补充元数据信息--可追溯
    # TODO 6.切分后的chunk持久化到磁盘文件
    # TODO 7.更新状态
    # TODO 8.添加节点到已完成列表
    return state