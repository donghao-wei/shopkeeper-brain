import os
import threading
from dotenv import load_dotenv, find_dotenv
from common.logging.logger import logger

load_dotenv(find_dotenv())

_reranker = None
_lock = threading.Lock()


def get_rerank_client():
    global _reranker
    if _reranker is None:
        with _lock:
            if _reranker is None:
                from FlagEmbedding import FlagReranker
                path = os.getenv("BGE_RERANKER_LARGE")
                if not path:
                    raise EnvironmentError("缺少环境变量 BGE_RERANKER_LARGE")
                fp16 = os.getenv("BGE_FP16", "false").lower() in ("true", "1")
                logger.info("开始初始化 BGE-Reranker 模型")
                _reranker = FlagReranker(path, use_fp16=fp16)
                logger.success("BGE-Reranker 模型初始化成功")
    return _reranker