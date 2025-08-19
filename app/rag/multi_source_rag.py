from app.rag.elastic_search_rag import KeywordRAGClient
from app.rag.milvus_rag import MilvusRAGClient
from app.rag.grahp_rag import GraphRAGClient
from app.rag.rag_result import RAGResult
from app.rag.rag_type import RAGType
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer, util


class MultiSourceRAG:
    _instance = None
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(MultiSourceRAG, cls).__new__(cls)
        return cls._instance

    def __init__(self,retrievers: list[RAGType] = [RAGType.KEYWORD_RAG,RAGType.VECTOR_RAG,RAGType.KG_RAG],
                 weights: list[float] = [0.2,0.4,0.4]):
        self.keyword_rag = KeywordRAGClient()
        self.vector_rag = MilvusRAGClient()
        self.kg_rag = GraphRAGClient()

        self.retrievers = retrievers
        self.embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        self.weight = {retriever: weights[id] for id, retriever in enumerate(retrievers)}

    def search(self, query_text: str, keywords: Optional[List[str]] = None, top_k: int = 5) -> List[RAGResult]:
        """
        多源RAG召回：文本和关键词分别走三种RAG，结果融合去重，最后rerank输出
        :param query_text: 查询文本
        :param keywords: 关键词列表
        :param top_k: 最终返回数量
        :return: 召回文档列表
        """
        # 1. ES召回（关键词）
        all_results:List[RAGResult] = []
        if keywords:
            for kw in keywords:
                if RAGType.KEYWORD_RAG in self.retrievers:
                    all_results.extend(self.keyword_rag.search(kw, size=3))
                if RAGType.KG_RAG in self.retrievers:
                    all_results.extend(self.kg_rag.search(kw,max_depth=2))

        all_results.extend(self.vector_rag.search(query_text, top_k=5))

        #4. 基于文本包含关系去重，保留文本量多的
        all_results = self._deduplicate_by_containment(all_results)

        # 5. Rerank（embedding相似度排序）
        all_results = self._rerank_by_embedding(query_text, all_results)
        return all_results[:top_k]
    
    def _deduplicate_by_containment(self, results: List[RAGResult]):
        """
        基于文本包含关系去重，保留文本量多的记录
        :param results: 待去重的结果列表
        :param text_key_candidates: 可能的文本字段名
        :return: 去重后的结果列表
        """        
        sorted_items = sorted(results, key=lambda x: len(x.content), reverse=True)
        unique_items = []
        for item in sorted_items:
            if not any(item.content in other.content for other in unique_items):
                unique_items.append(item)
        return unique_items
    
    def _get_weight(self, result: RAGResult):
        return self.weight[result.source]/sum(self.weight.values())
    
    def _rerank_by_embedding(self, query_text: str, results: List[RAGResult]):
        """
        基于embedding相似度对结果进行重排序
        :param query_text: 查询文本
        :param results: RAGResult列表
        :return: 重排序后的RAGResult列表
        """
        if not results:
            return results
        
        # 提取每个结果的文本内容
        texts = []
        for item in results:
            if item.content:
                texts.append(item.content)
            else:
                texts.append("")
        
        if not texts or all(text == "" for text in texts):
            return results
        
        query_emb = self.embedder.encode(query_text, convert_to_tensor=True)
        doc_embs = self.embedder.encode(texts, convert_to_tensor=True)
        
        sims = util.cos_sim(query_emb, doc_embs)[0].cpu().tolist()
        
        # 将相似度得分记录到RAGResult的score属性中
        for i, result in enumerate(results):
            result.score = sims[i] * self._get_weight(result)
        

        results.sort(key=lambda x: x.score, reverse=True)
        return results


