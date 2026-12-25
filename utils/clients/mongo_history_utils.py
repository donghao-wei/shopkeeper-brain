# utils/clients/mongo_history_utils.py
"""对话历史管理员：负责把对话存进 MongoDB，以及从里面取出来。"""
import os
import time
from datetime import datetime
from typing import List, Dict, Any
from bson import ObjectId
from dotenv import load_dotenv
from pymongo import MongoClient
from common.logging.logger import logger
# 读取 .env 里的配置（MONGO_URL、MONGO_DB_NAME）
load_dotenv()

#管理员上岗(链接)
class HistoryMongoTool:
    """负责连接 MongoDB，准备好 chat_message 这个集合。"""

    def __init__(self):
        self.client = MongoClient(os.getenv("MONGO_URL"))      # 脸上Mongo
        self.db = self.client[os.getenv("MONGO_DB_NAME")]      # 打开 kb002 库
        self.chat_message = self.db["chat_message"]            # 拿到 chat_message 这个集合
        # 建联合索引：按会话找最新记录会很快（上一关学的）
        self.chat_message.create_index([("session_id", 1), ("ts", -1)])#建索引
        logger.info(f"Successfully connected to MongoDB: {os.getenv('MONGO_DB_NAME')}")
_tool = None  # 全局只保留一个管理员，避免重复连接
def get_history_mongo_tool() -> HistoryMongoTool:
    global _tool
    if _tool is None:#第一次用才创建
        _tool = HistoryMongoTool()
    return _tool#之后都复用同一个
def save_chat_message(session_id: str, role: str, text: str,
                      rewritten_query: str = "",
                      item_names: List[str] = None,
                      image_urls: List[str] = None,
                      message_id: str = None) -> str:
    """存一条对话。传了 message_id 就更新那一条，没传就新增。"""
    document = {
        "session_id": session_id,            # 属于哪个会话
        "role": role,                        # user 或 assistant
        "text": text,                        # 对话内容
        "rewritten_query": rewritten_query or "",
        "item_names": item_names or [],      # 没传就存空列表，不存 null
        "image_urls": image_urls or [],
        "ts": datetime.now().timestamp(),    # 时间戳，用来排序
    }
    coll = get_history_mongo_tool().chat_message
    if message_id:
        coll.update_one({"_id": ObjectId(message_id)}, {"$set": document})
        return message_id
    return str(coll.insert_one(document).inserted_id)
def get_recent_messages(session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """取某个会话最近 limit条，按从旧到新返回。"""
    try:
        coll = get_history_mongo_tool().chat_message
        # 倒序 + limit：先拿到最新的 N 条
        messages = list(coll.find({"session_id": session_id}).sort("ts", -1).limit(limit))#只是找到这一场对话
        messages.reverse()  # 翻转成从旧到新，给大模型当上下文顺序才对
        return messages
    except Exception as e:
        logger.error(f"Error getting recent messages: {e}")
        return []
def clear_history(session_id: str) -> int:
    """清空某个会话的全部记录，返回删除条数。"""
    try:
        result = get_history_mongo_tool().chat_message.delete_many({"session_id": session_id})
        return result.deleted_count
    except Exception as e:
        logger.error(f"Error clearing history: {e}")
        return 0
def get_history_for_page(session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """给页面恢复用：取最近 limit 条，按旧到新返回，去掉 _id"""
    try:
        coll = get_history_mongo_tool().chat_message
        messages = list(
            coll.find({"session_id": session_id}, {"_id": 0})
            .sort("ts", -1)
            .limit(limit)
        )
        messages.reverse()
        return messages
    except Exception as e:
        logger.error(f"Error getting page history: {e}")
        return []
def update_message_item_names(ids: List[str], item_names: List[str]) -> int:
    """批量给一批记录补上商品名。"""
    try:
        result = get_history_mongo_tool().chat_message.update_many(
            {"_id": {"$in": [ObjectId(i) for i in ids]}},
            {"$set": {"item_names": item_names}})
        return result.modified_count
    except Exception as e:
        logger.error(f"Error updating item_names: {e}")
        return 0

# 直接运行这个文件时，执行下面的小测试
if __name__ == "__main__":
    sid = "test_session_001"
    save_chat_message(sid, "user", "你好")
    save_chat_message(sid, "assistant", "你好，有什么可以帮你？")
    save_chat_message(sid, "user", "这个万用表怎么换电池？", item_names=["混合万用表"])
    page_msgs = get_history_for_page(sid)
    print("页面用的：", len(page_msgs), page_msgs[0])
    messages = get_recent_messages(sid, limit=5)
    print(f"查到 {len(messages)} 条")

    for m in messages:
        print(m["role"], "：", m["text"])