"""
该案例演示了fastapi开发相关的知识点
fastapi
    是一个web开发框架，主要用于发开基于python语言的web服务(接口)
    uvicron
        web服务器  可以将开发好的web应用程序部署到服务区上
    开发最简单的fastapi应用
    #参数传递方式
        请求参数
            接口地址？参数名1=参数值1&参数名2-参数值2
            要求：处理函数的形参和请求中携带的参数名一致

        路径参数
            接口地址/参数1/参数2
            要求：处理函数的形参和占位符一致
            @app.get("/login/{aa}/{bb}")
            def login(aa:str,bb:str):
                return {"username":aa,"password":bb}
        请求体参数
            场景：
                参数安全性要求较高
                参数内容较大
                传递二进制数据
                结构化数据
            在fastapi中，只有post和put支持请求体参数
            class User(BaseModel):
                username: str
                password: str
            @app.get("/login/{aa}/{bb}")
            def login(user:User):
                return {"username":user.username,"password":user.password}
            fastapi
            响应纯文本
                return "文本"等价于return PlainTextResponse(conten='这是纯文本响应'，status_code=200)
                @app.get("/login")
                def login():
                    return "aaa":"hahaha"

"""
#同步代表一步一步执行，异步代表同时执行
import uvicorn
from fastapi import FastAPI
from openai import BaseModel

#创建fastapi应用实例
app=FastAPI()
#通过装饰器拦截请求 |||对外暴露接口访问路径
class User(BaseModel):
    username: str
    password: str
@app.get("/login/{aa}/{bb}")
def login(user:User):
    return {"username":user.username,"password":user.password}
#部署fastapi引用到uvicorn服务器
if __name__=="__main__":
    uvicorn.run(app,host="0.0.0.0",port=8000)#限制接收数据的网卡

