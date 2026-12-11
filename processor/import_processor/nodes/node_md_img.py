
"""
节点: 图片处理 (node_md_img)
为什么叫这个名字: 处理 Markdown 中的图片资源 (Image)。
未来要实现:
获取图片的信息
1. 扫描 Markdown 中的图片链接。
2. 将图片上传到 MinIO 对象存储。
3. (可选) 调用多模态模型生成图片描述。
4. 替换 Markdown 中的图片链接为 MinIO URL。
"""
import base64
import re
from mimetypes import guess_type
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import quote
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject
from common.config.lm_config import lm_config
from common.config.minio_config import minio_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.minio_utils import get_minio_client
from utils.lm.lm_utils import get_llm_client  # 文件名以你实际的为准
from utils.load_prompt import load_prompt
from utils.rate_limit_utils import apply_api_rate_limit

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
CONTEXT_CHARS = 100  # 上下文各取多少字符

@node_log("node_md_img")
def node_md_img(state: ImportGraphState) -> ImportGraphState:
    md_content, md_path_obj, images_dir_obj = step_1_validate_and_get_data(state)
    if not images_dir_obj.is_dir() or not any(images_dir_obj.iterdir()):
        logger.info(f"{md_path_obj} 没有图片，跳过图片处理")
        return state
    image_info_list = step_2_scan_images(md_content, images_dir_obj)
    if not image_info_list:
        logger.info("md 中没有被引用的图片，跳过图片处理")
        return state
    summaries = step_3_image_summary(image_info_list, md_path_obj.stem)
    urls = step_4_upload_images_get_url(image_info_list, md_path_obj.stem)
    new_md_content = step_5_md_content_image_replace(md_content, summaries, urls)
    new_md_path_obj = step_6_backup_new_md_content(new_md_content, md_path_obj)

    state["md_content"] = new_md_content
    state["md_path"] = str(new_md_path_obj)
    return state

@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state) -> Tuple[str, Path, Path]:
    md_path = state.get("md_path")
    if not md_path:
        raise ValueError("md_path 变量为空!")
    md_path_obj = Path(md_path)
    if not md_path_obj.exists():
        raise FileNotFoundError(f"{md_path_obj} 不存在!")

    md_content = md_path_obj.read_text(encoding="utf-8")
    state["md_content"] = md_content
    return md_content, md_path_obj, md_path_obj.parent / "images"

@step_log("step_2_scan_images")
def step_2_scan_images(md_content: str, images_dir_obj: Path) -> List[Tuple[str, str, Tuple[str, str]]]:
    image_info_list = []
    for image_file_obj in images_dir_obj.iterdir():
        img_name = image_file_obj.name
        if image_file_obj.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(img_name) + r".*?\)")
        match = pattern.search(md_content)
        if not match:
            logger.warning(f"{img_name} 没有被 md 引用，跳过")
            continue
        start, end = match.start(), match.end()
        pre_context = md_content[max(0, start - CONTEXT_CHARS):start]
        post_context = md_content[end:min(end + CONTEXT_CHARS, len(md_content))]
        image_info_list.append((img_name, str(image_file_obj), (pre_context, post_context)))
    logger.info(f"图片上下文识别完毕，数量: {len(image_info_list)}")
    return image_info_list
@step_log("step_3_image_summary")
def step_3_image_summary(image_info_list, root_folder: str) -> Dict[str, str]:
    summaries: Dict[str, str] = {}
    chain = get_llm_client(model=lm_config.vl_model) | StrOutputParser()

    for image_name, image_path, image_content in image_info_list:
        try:
            prompt_text = load_prompt("image_summary", root_folder=root_folder, image_content=image_content)
            b64 = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")
            mime = guess_type(image_name)[0] or "image/jpeg"
            message = HumanMessage(content=[
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": prompt_text},
            ])
            apply_api_rate_limit()
            summaries[image_name] = chain.invoke([message]).replace("\n", " ")
            logger.debug(f"{image_name} → {summaries[image_name]}")
        except Exception as e:
            logger.warning(f"{image_name} 生成摘要失败，使用默认值: {e}")
            summaries[image_name] = "图片描述"
    return summaries

@step_log("step_4_upload_images_get_url")
def step_4_upload_images_get_url(image_info_list, stem: str) -> Dict[str, str]:
    minio_client = get_minio_client()
    
    prefix = f"{minio_config.minio_img_dir}/{stem}/"  # 开头不带 /

    # 先清掉这个文件以前上传过的图片，避免旧图残留
    old_objects = minio_client.list_objects(minio_config.bucket_name, prefix=prefix, recursive=True)
    delete_list = [DeleteObject(obj.object_name) for obj in old_objects]
    for err in minio_client.remove_objects(minio_config.bucket_name, delete_list):
        logger.warning(f"删除旧图片出现问题: {err}")

    scheme = "https" if minio_config.minio_secure else "http"
    urls: Dict[str, str] = {}
    for image_name, image_path, _ in image_info_list:
        object_name = f"{prefix}{image_name}"
        try:
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=object_name,
                file_path=image_path,
                content_type=guess_type(image_name)[0] or "image/jpeg",
            )
            # quote：文件名里有中文、空格，必须编码，否则 md 图片链接会断
            urls[image_name] = f"{scheme}://{minio_config.endpoint}/{minio_config.bucket_name}/{quote(object_name)}"
        except Exception as e:
            logger.warning(f"{image_name} 上传失败，跳过: {e}")
    return urls

@step_log("step_5_md_content_image_replace")
def step_5_md_content_image_replace(md_content: str, summaries: Dict[str, str], urls: Dict[str, str]) -> str:
    for image_name, summary in summaries.items():
        url = urls.get(image_name)
        if not url:
            logger.warning(f"{image_name} 没有上传成功，保留原路径")
            continue
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")
        # sub 里用函数返回，避免描述或网址里的反斜杠被当成正则语法
        md_content = pattern.sub(lambda _m, s=summary, u=url: f"![{s}]({u})", md_content)
    return md_content

@step_log("step_6_backup_new_md_content")
def step_6_backup_new_md_content(md_content_new: str, md_path_obj: Path) -> Path:
    new_path_obj = md_path_obj.with_name(f"{md_path_obj.stem}_new.md")
    new_path_obj.write_text(md_content_new, encoding="utf-8")
    logger.info(f"新 md 已备份到: {new_path_obj}")
    return new_path_obj
if __name__ == "__main__":
    from processor.import_processor.state import create_default_state
    test_state = create_default_state(
        task_id="test_md_img_001",
        md_path=r"D:\temp_dir\H3C LA2608室内无线网关 用户手册-6W100-整本手册/H3C LA2608室内无线网关 用户手册-6W100-整本手册.md",  # 换成 pdf_to_md 输出的 md 路径
    )
    result = node_md_img(test_state)
    print("新 md 路径:", result["md_path"])