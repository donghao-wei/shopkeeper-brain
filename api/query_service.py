from utils.clients.mongo_history_utils import get_history_for_page, clear_history
import uuid
import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware
from processor.query_processor.state import create_query_default_state
from processor.query_processor.main_graph import query_app
from utils.path_util import PROJECT_ROOT
from utils.task_utils import *
from utils.sse_utils import create_sse_queue, push_to_session, SSEEvent, sse_generator
# PROJECT_ROOT 和 logger 的导入，照抄 file_import_service.py 顶部
app = FastAPI(title="query service", description="掌柜智库查询服务")#创建客户端
#跨域:允许浏览器从别的来源访问接口(开发阶段用*，上限改成具体域名)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


class QueryRequest(BaseModel):
    #前端提交问题时的请求体，Pydantic 会自动校验类型。
    query: str = Field(..., description="查询内容")#...表示必填
    session_id: str | None = Field(None, description="会话ID")
    is_stream: bool = Field(False, description="是否流式返回")


@app.get("/chat.html")
def chat():
    """返回聊天页面。让页面由后端提供，这样页面的相对路径才能打到本服务"""
    path = PROJECT_ROOT / "page" / "chat.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"页面不存在：{path}")
    return FileResponse(path)


def run_query_graph(session_id: str, user_query: str, is_stream: bool = True):
    """
    后厨:真正执行检索图
    它是普通def，被BackgroundTasks 丢尽线程池执行，不会卡住服务
    """
    try:
        clear_task(session_id)#清除这个会话的上一轮进度
        if is_stream:
            create_sse_queue(session_id)#流失才需要队列
        #状态改为处理中：task_utils内部会触发一次progress推送
        update_task_status(session_id, TASK_STATUS_PROCESSING, is_stream)
        #组装图的初始状态
        state = create_query_default_state(
            session_id=session_id, is_stream=is_stream, original_query=user_query)
        #执行检索图。图里每个节点开始或结束时，会更新进度并往队列放progress
        state = query_app.invoke(state)
        update_task_status(session_id, "completed", is_stream)
        if is_stream:
            #最后一张纸条:完整答案。生成器收到它就会关闭连接
            push_to_session(session_id, SSEEvent.FINAL, {
                "answer": state.get("answer"),
                "status": "completed",
                "image_urls": state.get("image_urls", [])})
        return state
    except Exception as e:
        update_task_status(session_id, "failed", is_stream)
        logger.exception(f"{user_query}：执行图流程报错")
        #出错也要通知前端，否则前端会一直转圈
        push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})
        return {"answer": "", "image_urls": []}#保证非流失分支不会拿到None


@app.post("/query")
def query(background_tasks: BackgroundTasks, request: QueryRequest):
    """
    服务员:收单
    流式:丢给后台，立刻返回取餐号
    非流式:当场等后厨做完，把答案一起返回
    """
    #没传session_id就生成一个全局唯一的
    session_id = request.session_id or str(uuid.uuid4())
    if request.is_stream:
        #把 run_query_graph 登记为后台任务，接口返回它才开始执行
        background_tasks.add_task(run_query_graph, session_id, request.query, True)
        return {"message": "结果正在处理中...", "session_id": session_id}
    #非流式:同步执行，等图跑完
    state = run_query_graph(session_id, request.query, False)
    return {"session_id": session_id, "message": "处理完成",
            "answer": state.get("answer"),
            "done_list": get_done_task_list(session_id),#已完成节点列表
            "image_urls": state.get("image_urls", [])}


@app.get("/stream/{session_id}")
def stream(session_id: str, request: Request):
    """
    取餐窗口:建立SSE长连接
    StreamingResponse 会不断迭代 sse_generator 每yield 一次就发一段给浏览器
    media_type 必须式 text/event-stream 浏览器才会按SSE处理
    """
    return StreamingResponse(sse_generator(session_id, request),
                             media_type="text/event-stream")


@app.get("/health")
def health():
    """健康检查。前端用它判断API：已连接."""
    return {"ok": True}
@app.get("/history/{session_id}")
def get_history_api(session_id: str):
    """页面恢复：返回这个会话的历史消息"""
    messages = get_history_for_page(session_id)
    return {"session_id": session_id, "messages": messages}


@app.delete("/history/{session_id}")
def clear_history_api(session_id: str):
    """清空：删除这个会话的全部记录"""
    deleted = clear_history(session_id)
    return {"session_id": session_id, "deleted": deleted}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)