from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
from sentence_transformers import SentenceTransformer
from app.rag.rag_result import RAGResult
from app.rag.rag_type import RAGType
from typing import List, Dict, Any, Optional
from app.logger import logger

class MilvusVectorClient:
    def __init__(self, collection_name, model_name="BAAI/bge-small-en", host="localhost", port="19530"):
        self.collection_name = collection_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

        #连接Milvus数据库
        connections.connect("default", host=host, port=port)

        #定义 schema 并创建 collection
        self.collection = self._create_or_load_collection()

    def _create_or_load_collection(self):
        #获取旧的数据库 或 创建一个新的数据库
        if utility.has_collection(self.collection_name):
            collection = Collection(self.collection_name)
        else:
            fields = [
                FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, auto_id=False, max_length=64),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dim),
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=4096),
            ]
            schema = CollectionSchema(fields, description="RAG 文本块向量库")
            collection = Collection(name=self.collection_name, schema=schema)
            collection.create_index(
                field_name="embedding",
                index_params={"index_type": "IVF_FLAT", "metric_type": "L2", "params": {"nlist": 128}}
            )
        collection.load()
        return collection

    def search(self, query: str, top_k=3):
        """使用 query 检索最相近的文本块"""
        query_vec = self.model.encode([query]).tolist()
        results = self.collection.search(
            data=query_vec,
            anns_field="embedding",
            param={"metric_type": "L2", "params": {"nprobe": 10}},
            limit=top_k,
            output_fields=["text"]
        )
        return [hit.entity.get("text") for hit in results[0]]
    
class MilvusRAGClient:
    collection_name = "architecture_milvus_knowledge"
    milvus_client: MilvusVectorClient = MilvusVectorClient(collection_name = collection_name)

    def search(self, query:str, top_k=3):
        recalls = self.milvus_client.search(query,top_k)
        result = [RAGResult(content=recall, source=RAGType.VECTOR_RAG) for recall in recalls]
        return result


