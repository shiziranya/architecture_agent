from elasticsearch import Elasticsearch, exceptions
from typing import Any, Dict, List, Optional, Union
from app.rag.rag_result import RAGResult
from app.rag.rag_type import RAGType
from loguru import logger

class ElasticSearchClient:
    def __init__(self, 
                 hosts: List[str], 
                 username: Optional[str] = None, 
                 password: Optional[str] = None, 
                 **kwargs):
        self.es = Elasticsearch(hosts, basic_auth=(username, password) if username and password else None, **kwargs)

    def create_index(self, 
                     index: str, 
                     mappings: Optional[Dict[str, Any]] = None, 
                     settings: Optional[Dict[str, Any]] = None) -> bool:
        """创建索引
        index：数据库索引名称
        mappings：数据库的格式
        mappings = {
        "properties": {
            "keyword": {"type": "keyword"},
            "description": {"type": "text"}
        }
    }
        """
        try:
            if not self.es.indices.exists(index=index):
                body = {}
                if settings:
                    body['settings'] = settings
                if mappings:
                    body['mappings'] = mappings
                self.es.indices.create(index=index, body=body)
            return True    
        except Exception as e:
            print(f"创建索引失败:{e}")  
            return False

    def insert_doc(self,
                index: str, 
                doc: Dict[str, Any], 
                doc_id: Optional[str] = None) -> Optional[str]:
        """插入文档
        index：数据库索引名称
        doc = {
        "keyword": "ICU",
        "description": "重症监护室（Intensive Care Unit），用于对危重病人进行连续监护和治疗。"
        }
        """
        try:
            resp = self.es.index(index=index, id=doc_id, document=doc)
            return resp.get('_id')
        except exceptions.ElasticsearchException as e:
            print(f"插入文档失败: {e}")
            return None

    def get_doc(self, index: str, doc_id: str) -> Optional[Dict[str, Any]]:
        """获取文档"""
        try:
            resp = self.es.get(index=index, id=doc_id)
            return resp.get('_source')
        except exceptions.NotFoundError:
            print(f"文档未找到: {doc_id}")
            return None
        except exceptions.ElasticsearchException as e:
            print(f"获取文档失败: {e}")
            return None

    def update_doc(self, index: str, doc_id: str, update_fields: Dict[str, Any]) -> bool:
        """更新文档（部分字段）"""
        try:
            self.es.update(index=index, id=doc_id, body={"doc": update_fields})
            return True
        except exceptions.ElasticsearchException as e:
            print(f"更新文档失败: {e}")
            return False

    def delete_doc(self, index: str, doc_id: str) -> bool:
        """删除文档"""
        try:
            self.es.delete(index=index, id=doc_id)
            return True
        except exceptions.NotFoundError:
            print(f"文档未找到: {doc_id}")
            return False
        except exceptions.ElasticsearchException as e:
            print(f"删除文档失败: {e}")
            return False

    def search(self, index: str, query: Dict[str, Any], size: int = 10) -> List[Dict[str, Any]]:
        """搜索文档"""
        try:
            resp = self.es.search(index=index, body={"query": query}, size=size)
            hits = resp.get('hits', {}).get('hits', [])
            return [hit['_source'] for hit in hits]
        except exceptions.ElasticsearchException as e:
            print(f"搜索失败: {e}")
            return []



class KeywordRAGClient:
    index_name = "architecture_es_knowledge"
    mappings = {
        "properties": {
            "keyword": {
                "type": "keyword",
                "fields": {
                    "analyzed": {"type": "text"}
                }
            },
            "description": {"type": "text"}
        }
    }
    ESclient: ElasticSearchClient

    def __init__(self, reset_index: bool = False, **kwargs):
        self.ESclient = ElasticSearchClient(hosts=["http://localhost:9200"], **kwargs)
        if reset_index:
            self.drop_index()
        self.ESclient.create_index(index=self.index_name, mappings=self.mappings)

    def drop_index(self):
        try:
            if self.ESclient.es.indices.exists(index=self.index_name):
                self.ESclient.es.indices.delete(index=self.index_name)
                print(f"索引 {self.index_name} 已删除")
        except Exception as e:
            print(f"删除索引失败: {e}")

    def insert_keywords(self, doc_list: List[dict]):
        for doc in doc_list:
            self.ESclient.insert_doc(index=self.index_name, doc=doc)

    def search(self, keyword: str , size: int = 10) -> List[dict]:
        """
        对关键词进行模糊和分词相似度搜索，返回相关结果。
        :param keywords: 查询关键词
        :param size: 返回结果数量
        :return: 匹配的文档列表
        """
        query={
            "match": {
                "keyword": keyword
            }
        }
        try:
            resp = self.ESclient.es.search(index=self.index_name, body={"query": query}, size=size)
            hits = resp.get('hits', {}).get('hits', [])
            recalls = [hit['_source']["description"] for hit in hits]
            results = [RAGResult(content=recall, source = RAGType.KEYWORD_RAG) for recall in recalls]
            return results
        except Exception as e:
            print(f"关键词模糊搜索失败: {e}")
            return []
        