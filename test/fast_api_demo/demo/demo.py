import uvicorn
from fastapi import FastAPI
from utils.lm.lm_utils import get_llm_client

app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware
#后端加跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],#允许哪些网站来请求
    allow_methods=["*"],#允许哪些请求方式（GET、POST 等）。
    allow_headers=["*"],#允许带哪些请求头。
)
@app.get("/jitang")
def gen_jitang():
    #获取模型客户端
    llm_model=get_llm_client()
    res=llm_model.invoke("你是一个擅长生成励志句子的鸡汤专家，帮我生成一段励志的句子，不要超过50字，每一次不要重复")
    return{
        "鸡汤":res.content,
        "作者":"lxunx",
    }
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)