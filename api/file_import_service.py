import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List   # 文档漏了这行，会报 NameError

import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from starlette.middleware.cors import CORSMiddleware

from common.logging.logger import logger
# 按你项目里主图文件的真实名字导入（你的是 main_grapy）
from processor.import_processor.main_grapy import kb_import_app
from processor.import_processor.state import get_default_state
from utils.path_util import PROJECT_ROOT
# 写明具体名字，缺哪个会直接告诉你
from utils.task_utils import (
    add_running_task, add_done_task, update_task_status,
    get_task_status, get_done_task_list, get_running_task_list,
)

app = FastAPI(title="import service", description="掌柜智库导入服务")
#跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- 1. 返回前端页面 ----------
@app.get("/import.html")
async def get_import_page():
    html_abs_path = PROJECT_ROOT / "page" / "import.html"
    if not html_abs_path.exists():
        logger.error(f"前端页面不存在：{html_abs_path}")
        raise HTTPException(status_code=404, detail="import.html page not found")
    return FileResponse(path=html_abs_path, media_type="text/html")


# ---------- 2. 后台任务：跑 LangGraph ----------
def run_graph_task(task_id: str, local_dir: str, local_file_path: str):
    try:
        update_task_status(task_id, "processing")
        logger.info(f"[{task_id}] 开始执行流水线：{local_file_path}")

        init_state = get_default_state()
        init_state["task_id"] = task_id
        init_state["local_dir"] = local_dir
        init_state["local_file_path"] = local_file_path

        # stream 默认返回 {节点名: 节点输出}，每完成一个节点产出一次
        for event in kb_import_app.stream(init_state):
            for node_name, _ in event.items():
                logger.info(f"[{task_id}] 节点完成：{node_name}")

        update_task_status(task_id, "completed")
    except Exception as e:
        update_task_status(task_id, "failed")
        logger.error(f"[{task_id}] 流水线失败：{e}", exc_info=True)


# ---------- 3. 上传接口 ----------
# 改动：用 def 而不是 async def。里面是阻塞的文件写入，
# 用 def 时 FastAPI 会放到线程池，不会卡住其他请求（比如状态轮询）
@app.post("/upload", summary="文件上传接口")
def upload_files(background_tasks: BackgroundTasks, files: List[UploadFile] = File(...)):
    # 改动：先校验类型，避免传了不支持的文件还显示"处理中"
    for f in files:
        if Path(f.filename).suffix.lower() not in {".pdf", ".md"}:
            raise HTTPException(status_code=400, detail=f"仅支持 pdf / md：{f.filename}")

    today_dir = PROJECT_ROOT / "output" / datetime.now().strftime("%Y%m%d")
    task_ids = []

    for file in files:
        task_id = str(uuid.uuid4())
        task_ids.append(task_id)

        add_running_task(task_id, "upload_file")

        task_dir: Path = today_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)
        # 改动：只取文件名，防止文件名里带路径
        local_file: Path = task_dir / Path(file.filename).name
        with local_file.open("wb") as buf:
            shutil.copyfileobj(file.file, buf)

        add_done_task(task_id, "upload_file")

        background_tasks.add_task(run_graph_task, task_id, str(task_dir), str(local_file))

    return {"code": 200, "message": f"上传成功，共 {len(files)} 个文件", "task_ids": task_ids}


# ---------- 4. 状态查询接口 ----------
@app.get("/status/{task_id}", summary="任务状态查询")
def get_task_progress(task_id: str) -> Dict[str, Any]:
    return {
        "code": 200,
        "task_id": task_id,
        "status": get_task_status(task_id),          # pending/processing/completed/failed
        "done_list": get_done_task_list(task_id),
        "running_list": get_running_task_list(task_id),
    }


if __name__ == "__main__":
    uvicorn.run(app=app, host="127.0.0.1", port=8000)