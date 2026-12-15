import uvicorn
from fastapi import FastAPI

# app = FastAPI()
#
# # 访问 http://127.0.0.1:8000/
# @app.get("/")
# async def root():
#     return {"message": "Hello World"}
#
# # 访问 http://127.0.0.1:8000/items/5?q=somequery
# # item_id: 路径参数 (自动转为 int)
# # q: 查询参数 (可选，默认 None)
# @app.get("/items/{item_id}")
# async def read_item(item_id: int, q: str | None = None):
#     return {"item_id": item_id, "q": q}
#
# # 接收? skip=? & limit = ?
# @app.get("/items/")
# def read_item(skip: int = 0, limit: int = 10):
#     return {"skip": skip, "limit": limit}
#
# # 展示如何定义数据结构，FastAPI 会自动进行类型检查和错误提示。
# from pydantic import BaseModel
#
# # 定义数据模型
# class Item(BaseModel):
#     name: str
#     price: float
#     is_offer: bool = None
#
# # 使用 Header 和 Cookie 类型注解获取请求头和 Cookie 数据。
# # POST 请求接收 JSON 数据
# @app.post("/items/")
# def create_item(item: Item):
#     # item 已经是验证过的 Item 对象
#     # 如果客户端传来的 price 是字符串 "abc"，FastAPI 会自动报错
#     return {"item_name": item.name, "item_price": item.price}
# 路由处理函数返回一个 Pydantic 模型实例，FastAPI 将自动将其转换为 JSON 格式，并作为响应发送给客户端：
# 路由处理函数返回一个 Pydantic 模型实例，FastAPI 将自动将其转换为 JSON 格式，并作为响应发送给客户端：

# 路由处理函数返回一个 Pydantic 模型实例，FastAPI 将自动将其转换为 JSON 格式，并作为响应发送给客户端：
#使用 RedirectResponse 实现重定向，将客户端重定向到 /items/ 路由。
# from fastapi.responses import RedirectResponse
#
#
# from fastapi import HTTPException
# from langgraph_sdk.schema import Item
#
# app = FastAPI()
# @app.post("/items/return")
# def create_item(item: Item):
#     return item
# @app.get("/redirect")
# def redirect():
#     return RedirectResponse(url="/items/")
#
# #使用 HTTPException 抛出异常，返回自定义的状态码和详细信息。
# #以下实例在 item_id 为 42 会返回 404 状态码：
# @app.get("/items/{item_id}")
# def read_item(item_id: int):
#     if item_id == 42:
#         raise HTTPException(status_code=404, detail="Item not found")
#     return {"item_id": item_id}
# from fastapi.responses import JSONResponse
# app=FastAPI()
# @app.get("/api/user")
# def get_user():
#     # 等价于直接 return {"name": "张三", "age": 20}（FastAPI 自动转 JSONResponse）
#     return JSONResponse(
#         content={"name": "张三", "age": 20},
#         status_code=200,  # 可选，默认 200
#         headers={"X-Custom-Header": "custom-value"}  # 可选，自定义响应头
#     )
# from fastapi.responses import StreamingResponse
# import asyncio
# app = FastAPI()
# async def generate_stream():
#     # 模拟流式输出（逐字返回）
#     words = ["你", "好", "，", "这", "是", "流", "式", "响", "应"]
#     for word in words:
#         await asyncio.sleep(0.5)#睡0.5秒
#         yield word.encode("utf-8")  # 流式输出需返回字节流
#
# @app.get("/stream")
# async def stream_response():
#     return StreamingResponse(generate_stream(), media_type="text/event-stream")
from fastapi.responses import Response
app = FastAPI()
@app.get("/custom")
def custom_response():
    # 返回二进制数据，指定自定义 MIME 类型
    return Response(
        content=b"custom binary data",
        media_type="application/octet-stream",
        status_code=200
    )
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)