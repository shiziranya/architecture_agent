from typing import Optional,List,Literal
from app.tool.base import BaseTool
from app.rag.multi_source_rag import MultiSourceRAG

class DatabaseSearch(BaseTool):
    name:str = "database_search"
    description:str = """The tool performs multi-source retrieval from the database by inputting query string and keywords, and returns the most relevant knowledge fragments.
    The "query" parameter will perform vector database matching, and the "keywords" parameter will perform keyword query and knowledge graph query."""
    parameters: dict = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "(required) The search query to database query",
            },
            "keywords": {
                "type": "array",
                "description": "(required) A list of keywords to database query, Keywords should be simple word",
                "items": {
                    "type": "string",
                    "description": "Keyword to database query"
                },
            },
            "num_results": {
                "type": "integer",
                "description": "(optional) The number of search results to return. Default is 10.",
                "default": 5,
            },
        },
        "required": ["query", "keywords"]
    }
    multi_source_rag: MultiSourceRAG = MultiSourceRAG()

    async def execute(self, query: str, keywords: list[str], num_results:int = 5) -> List[str]:
        """
        Execute a multi-source RAG search and return a list of result contents.

        Args:
            query (str): The search query.
            keywords (list[str]): The keywords to use for search.
            num_results: The number of search results to return.
        Returns:
            List[str]: A list of result contents matching the search query.
        """
        # 调用多源RAG检索
        results = self.multi_source_rag.search(query, keywords, top_k = num_results)
        # 提取内容字段
        contents = [f"""CONTEXT {id}
                    {result.content}"""
                    for id, result in enumerate(results)]
        return contents
        
