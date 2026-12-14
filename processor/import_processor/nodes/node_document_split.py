import json
import re
from pathlib import Path
from typing import Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.task_utils import add_running_task, add_done_task
CHUNK_MAX_SIZE = 1000   # 合并后的上限
CHUNK_SIZE = 600        # 超过它就切
CHUNK_OVERLAP = 50      # 相邻小块重叠字符数
CHUNK_MIN = 400         # 小于等于它，才尝试合并
@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)
    为什么叫这个名字: 将长文档切分成小的 Chunks (切片) 以便检索。
    """
    # 1. 进行任务和日志处理
    add_running_task(state['task_id'], 'node_document_split')
    # 2. 获取并校验参数
    md_content, file_title, md_path = step_1_validate_get_data(state)
    # 3. 根据语义(标题进行内容的切割)
    chunks = step_2_split_document_by_title(md_content, file_title)
    # 4. 进行chunks的精细切割(切+合)
    chunks = step_3_refine_split_and_merge_chunks(chunks)
    # 5. 补充parent_title和part属性
    step_4_padding_chunks_metadata(chunks)
    # 6. 备份chunks的内容
    step_5_backup_chunks_json(chunks, md_path)
    # 7. 更新state
    state["chunks"] = chunks
    add_done_task(state['task_id'], 'node_document_split')
    return state
@step_log("step_1_validate_get_data")
def step_1_validate_get_data(state) -> tuple[str, str, str]:
    md_content = state.get("md_content")
    file_title = state.get("file_title")
    md_path = state.get("md_path")

    if not md_content:
        if not md_path or not Path(md_path).is_file():
            raise ValueError("md_content 为空，md_path 也为空或文件不存在，无法继续")
        md_content = Path(md_path).read_text(encoding="utf-8")
        state["md_content"] = md_content
    if not file_title:
        file_title = Path(md_path).stem if md_path else "default"
        logger.warning(f"file_title 为空，使用默认值: {file_title}")
        state["file_title"] = file_title

    md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
    return md_content, file_title, md_path


@step_log("step_2_split_document_by_title")
def step_2_split_document_by_title(md_content: str, file_title: str) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    current_title = None                 # 当前完整标题，如 "# A_## B"
    current_content_lines: list[str] = []   # 当前标题下的正文（篮子）
    orphan_lines: list[str] = []            # 第一个标题之前的文字,前言孤儿
    has_flushed_first_chunk = False
    is_code = False                         # 是否在代码块里
    heading_stack: list = []                # 记录 1~6 级标题
    title_reg = re.compile(r"^#{1,6}\s.+")#手册
    for line in md_content.splitlines():
        line_strip = line.strip()#去除文件里的标题和内容
        if not line_strip:
            continue
        # 代码块标记行：切换状态
        if line_strip.startswith("```") or line_strip.startswith("~~~"):
            is_code = not is_code
            (orphan_lines if not current_title else current_content_lines).append(line_strip)
            continue
        # 代码块内部：里面的 # 不是标题
        if is_code:
            (orphan_lines if not current_title else current_content_lines).append(line)
            continue
        if title_reg.match(line_strip):
            heading_level = len(line_strip) - len(line_strip.lstrip("#"))#
            # 遇到新标题：把上一个标题下攒的内容打包
            if current_title and current_content_lines:
                if not has_flushed_first_chunk and orphan_lines:
                    current_content_lines = orphan_lines + current_content_lines
                    has_flushed_first_chunk = True
                    orphan_lines = []
                chunks.append({
                    "title": current_title,
                    "content": f"{current_title}\n" + "\n".join(current_content_lines),
                    "file_title": file_title,
                })
                current_content_lines = []
            # 维护标题栈，拼出完整标题
            while len(heading_stack) < heading_level:
                heading_stack.append(None)
            heading_stack = heading_stack[:heading_level]#砍掉比它深的层级
            heading_stack[heading_level - 1] = line_strip#这一级换成了新标题
            current_title = "_".join(h for h in heading_stack if h)
            continue
        (orphan_lines if not current_title else current_content_lines).append(line)
    # 循环结束，篮子里还剩最后一段
    if current_title and (current_content_lines or (not has_flushed_first_chunk and orphan_lines)):
        if not has_flushed_first_chunk and orphan_lines:
            current_content_lines = orphan_lines + current_content_lines
        chunks.append({
            "title": current_title,
            "content": f"{current_title}\n" + "\n".join(current_content_lines),
            "file_title": file_title,
        })
    elif not current_title and orphan_lines:      # 整篇文档一个标题都没有
        chunks.append({
            "title": file_title,
            "content": "\n".join(orphan_lines),
            "file_title": file_title,
        })
    logger.info(f"按标题切分完成，块数: {len(chunks)}")
    return chunks
def _split_chunk_content(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    """把一个超长块切成多个子块"""
    content = chunk["content"]
    prefix = chunk["title"] + "\n"
    # 没有标题的整篇文档，content 不是以标题开头，不能照切
    body = content[len(prefix):] if content.startswith(prefix) else content
    # 标题很长时，chunk_size 可能变得很小甚至小于重叠值，这里兜个底
    chunk_size = max(CHUNK_SIZE - len(prefix), CHUNK_OVERLAP * 4)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " "],
    )
    return [
        {
            "file_title": chunk.get("file_title"),
            "parent_title": chunk["title"],
            "title": f"{chunk['title']}_{index}",
            "part": index,
            "content": prefix + text,
        }
        for index, text in enumerate(splitter.split_text(body), start=1)
    ]
def _merge_chunk_content(refine_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同一个 parent_title 下，base 不超过 400 且合并后不超过 1000，就合并"""
    merged: list[dict[str, Any]] = []
    base_chunk = None
    for next_chunk in refine_chunks:
        if base_chunk is None:
            base_chunk = next_chunk
            continue
        can_merge = False
        if len(base_chunk["content"]) <= CHUNK_MIN:
            parent = base_chunk.get("parent_title")
            if parent and parent == next_chunk.get("parent_title"):
                next_text = next_chunk["content"][len(parent) + 1:]   # 去掉重复的标题行
                if len(base_chunk["content"]) + len(next_text) <= CHUNK_MAX_SIZE:
                    base_chunk["content"] += "\n" + next_text
                    can_merge = True
        if not can_merge:
            merged.append(base_chunk)
            base_chunk = next_chunk
    if base_chunk:                  # 最后一定剩一个 base
        merged.append(base_chunk)
    logger.info(f"短块合并完成，合并后块数: {len(merged)}")
    return merged
@step_log("step_3_refine_split_and_merge_chunks")
def step_3_refine_split_and_merge_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    refine_chunks: list[dict[str, Any]] = []
    for chunk in chunks:
        if len(chunk["content"]) > CHUNK_SIZE:
            refine_chunks.extend(_split_chunk_content(chunk))
        else:
            refine_chunks.append(chunk)
    logger.info(f"超长块切割后，块数: {len(refine_chunks)}")
    return _merge_chunk_content(refine_chunks)
@step_log("step_4_padding_chunks_metadata")
def step_4_padding_chunks_metadata(chunks: list[dict[str, Any]]) -> None:
    for chunk in chunks:
        chunk.setdefault("parent_title", chunk["title"])
        chunk.setdefault("part", 1)
@step_log("step_5_backup_chunks_json")
def step_5_backup_chunks_json(chunks: list[dict[str, Any]], md_path) -> None:
    if not md_path:
        logger.warning("md_path 为空，跳过 chunks 备份")
        return
    json_path_obj = Path(md_path).parent / f"{Path(md_path).stem}.json"
    json_path_obj.write_text(json.dumps(chunks, ensure_ascii=False, indent=4), encoding="utf-8")
    logger.info(f"chunks 已备份到: {json_path_obj}")
if __name__ == "__main__":
    state = {
        "md_path": r"D:\temp_dir\H3C LA2608室内无线网关 用户手册-6W100-整本手册/H3C LA2608室内无线网关 用户手册-6W100-整本手册.md",
        "task_id": "test_split_001",
        "md_content": "",
        "file_title": "H3C LA2608室内无线网关 用户手册",
    }
    result = node_document_split(state)
    print("共切出", len(result["chunks"]), "块")
    for c in result["chunks"][:5]:
        print(len(c["content"]), "|", c["title"])
