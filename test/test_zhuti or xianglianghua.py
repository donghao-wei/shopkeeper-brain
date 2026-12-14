from utils.clients.milvus_utils import get_milvus_client
from utils.lm.embedding_utils import get_bge_m3_ef
from common.config.milvus_config import milvus_config

ef = get_bge_m3_ef()
q = ef.encode_documents(["华为手机"])["dense"][0].tolist()

res = get_milvus_client().search(
    collection_name=milvus_config.item_name_collection,
    data=[q],
    anns_field="dense_vector",
    limit=3,
    output_fields=["item_name", "file_title"],
)
print(res)
for c in result_state["embeddings_content"]:
    print(len(c["dense_vector"]), len(c["sparse_vector"]))