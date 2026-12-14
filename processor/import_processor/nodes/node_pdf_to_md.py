import shutil
import time
from pathlib import Path
from typing import Tuple

import requests

from common.config.mineru_config import mineru_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.path_util import PROJECT_ROOT
"""
    节点: PDF转Markdown (node_pdf_to_md)
    为什么叫这个名字: 核心任务是将 PDF 非结构化数据转换为 Markdown 结构化数据。
    未来要实现:
    1. 调用 MinerU (magic-pdf) 工具。
    2. 将 PDF 转换成 Markdown 格式。
    3. 将结果保存到 state["md_content"]。
    """

@node_log("node_pdf_to_md")
def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    pdf_path_obj, local_dir_obj = step_1_validate_and_get_data(state)
    zip_url = step_2_upload_and_poll(pdf_path_obj)
    md_path_obj = step_3_download_and_extract(zip_url, local_dir_obj, pdf_path_obj.stem)
    state["md_path"] = str(md_path_obj)          # 注意：转成字符串
    return state


@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state) -> Tuple[Path, Path]:

    pdf_path = state.get("pdf_path")

    if not pdf_path:
        raise ValueError("pdf_path 为空，无法读取文件")
    local_dir = state.get("local_dir")
    if not local_dir:
        local_dir = PROJECT_ROOT / "output"
        state["local_dir"] = str(local_dir)

    pdf_path_obj, local_dir_obj = Path(pdf_path), Path(local_dir)
    if not pdf_path_obj.is_file():
        raise ValueError(f"pdf 文件不存在: {pdf_path_obj}")
    local_dir_obj.mkdir(parents=True, exist_ok=True)
    return pdf_path_obj, local_dir_obj


@step_log("step_2_upload_and_poll")
def step_2_upload_and_poll(pdf_path_obj: Path) -> str:
    if not mineru_config.base_url or not mineru_config.api_key:
        raise ValueError("MinerU 配置缺失，请检查 .env")

    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {mineru_config.api_key}",
    }

    # 1. 申请上传地址 + batch_id
    resp = requests.post(
        f"{mineru_config.base_url}/file-urls/batch",
        headers=header,
        json={"files": [{"name": pdf_path_obj.name}], "model_version": "vlm"},
    )
    if resp.status_code != 200:
        raise RuntimeError(f"申请上传地址失败，状态码: {resp.status_code}")
    body = resp.json()
    if body["code"] != 0:
        raise RuntimeError(f"申请上传地址业务失败: {body['code']} {body['msg']}")
    upload_url = body["data"]["file_urls"][0]
    batch_id = body["data"]["batch_id"]

    # 2. 上传文件（PUT 要关掉代理，否则签名校验会失败）
    with requests.Session() as session:
        session.trust_env = False
        up = session.put(upload_url, data=pdf_path_obj.read_bytes())
        if up.status_code != 200:
            raise RuntimeError(f"上传文件失败，状态码: {up.status_code}")

    # 3. 轮询结果：拿到结果 / 失败 / 超时 三种情况结束
    poll_url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"
    timeout, interval = 600, 3
    start = time.time()
    while True:
        if time.time() - start > timeout:
            raise TimeoutError("轮询 MinerU 超时")
        try:
            r = requests.get(poll_url, headers=header)
        except Exception:
            logger.warning("轮询请求异常，稍后重试")
            time.sleep(interval)
            continue
        if r.status_code != 200:
            if 500 <= r.status_code < 600:          # 服务端问题，给机会重试
                time.sleep(interval)
                continue
            raise RuntimeError(f"轮询失败，状态码: {r.status_code}")

        data = r.json()
        if data["code"] != 0:
            raise RuntimeError(f"轮询业务异常: {data['code']} {data['msg']}")
        result = data["data"]["extract_result"][0]
        state_text = result["state"]
        if state_text == "done":
            return result["full_zip_url"]
        if state_text == "failed":
            raise RuntimeError(f"MinerU 解析失败: {result.get('err_msg')}")
        logger.info(f"解析中，状态: {state_text}")
        time.sleep(interval)


@step_log("step_3_download_and_extract")
def step_3_download_and_extract(zip_url: str, local_dir_obj: Path, stem: str) -> Path:
    resp = requests.get(zip_url, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"下载 zip 失败: {zip_url}")
    zip_path = local_dir_obj / f"{stem}_result.zip"
    zip_path.write_bytes(resp.content)

    extract_dir = local_dir_obj / stem
    if extract_dir.is_dir():
        shutil.rmtree(extract_dir)               # 清掉旧结果，避免干扰
    extract_dir.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(zip_path, extract_dir)

    md_files = list(extract_dir.rglob("*.md"))
    if not md_files:
        raise RuntimeError(f"解压后没有找到 md 文件: {extract_dir}")

    for md in md_files:                          # 优先：和 pdf 同名
        if md.stem == stem:
            return md
    target = next((m for m in md_files if m.name.lower() == "full.md"), md_files[0])
    return target.rename(target.with_name(f"{stem}.md"))   # 统一改名成 {stem}.md
if __name__ == "__main__":
    from processor.import_processor.state import create_default_state

    test_state = create_default_state(
        task_id="test_pdf2md_001",
        pdf_path=r"D:\Atguigu\git和掌惠智库\knowle new tacher\261019_AI全能\14_尚硅谷大模型技术之掌柜智库项目\2.资料\doc\H3C LA2608室内无线网关 用户手册-6W100-整本手册.pdf",
        local_dir=r"D:\temp_dir",
    )
    result = node_pdf_to_md(test_state)
    print("md 路径:", result["md_path"])