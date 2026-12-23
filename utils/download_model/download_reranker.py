import os
BASE = r"D:\uve\workspace\shopkeeper-brain-1019\models"
os.environ["MODELSCOPE_CACHE"] = BASE + r"\_cache"   # 必须在 import 之前

from modelscope.hub.snapshot_download import snapshot_download

path = snapshot_download(
    ignore_file_pattern=[r"\.bin$", r"onnx"],
    model_id="BAAI/bge-reranker-large",
    local_dir=BASE + r"\bge-reranker-large",
)
print("下载完成：", path)