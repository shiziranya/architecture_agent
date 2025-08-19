from py2neo import Graph, Node, Relationship, NodeMatcher, RelationshipMatcher
from typing import Any, Dict, List, Optional, Set
from collections import deque
from app.rag.rag_result import RAGResult
from app.rag.rag_type import RAGType
import json

class Neo4jService:
    def __init__(self, uri="bolt://localhost:7687", user="neo4j", password="00000000"):
        """
        初始化图数据库连接
        :param uri: Neo4j连接地址
        :param user: 用户名
        :param password: 密码
        """
        self.graph = Graph(uri, auth=(user, password))
        self.node_matcher = NodeMatcher(self.graph)
        self.rel_matcher = RelationshipMatcher(self.graph)

    def get_node(self, key: str, value: Any, label: str = None) -> Optional[Node]:
        try:
            if label:
                return self.node_matcher.match(label, **{key: value}).first()
            return self.node_matcher.match(**{key: value}).first()
        except Exception as e:
            print(f"查询节点失败: {e}")
            return None

    def fuzzy_get_nodes(self, key: str, value: Any, label:str = None):
        try:
            if label:
                return self.node_matcher.match(label).where(f"_.{key} CONTAINS '{value}'").first()
            return self.node_matcher.match().where(f"_.{key} CONTAINS '{value}'").first()
        except Exception as e:
            print(f"模糊查询节点失败: {e}")
            return None
        
        
    def get_relationship(self, from_key: str, from_value: Any,
                        to_key: str, to_value: Any,
                        rel_type: str = None) -> Optional[Relationship]:
        try:
            node1 = self.get_node(from_key, from_value)
            node2 = self.get_node(to_key, to_value)
            if node1 and node2:
                if rel_type:
                    return self.rel_matcher.match((node1, node2), r_type=rel_type).first()
                return self.rel_matcher.match((node1, node2)).first()
            return None
        except Exception as e:
            print(f"查询关系失败: {e}")
            return None
    
    def node_to_dict(self,node):
        node_class = set(node.labels).pop() if node.labels else "其他"
        node_name = node.get("name", "")
        node_desc = node.get("desc", "")
        node_info = {k: v for k, v in dict(node).items() if k not in ("name", "desc")}
        node_obj = {"node_class": node_class,
                "node_name": node_name,
                "node_desc": node_desc,
                "node_info": node_info}
        return node_obj
    
    def rel_to_dict(self,rel):
        relation_type = int(rel.__class__.__name__) if rel.__class__.__name__.isdigit() else rel.__class__.__name__
        start_node_name = rel.start_node.get("name", "")
        end_node_name = rel.end_node.get("name", "")
        relation_info = {k: v for k, v in dict(rel).items() if k not in ("relation_type",)}
        rel_obj = {
                "relation_type": relation_type,
                "start_node_name": start_node_name,
                "end_node_name": end_node_name,
                "relation_info": relation_info
            }
        return rel_obj


class GraphRAGClient:
    graph: Neo4jService
    def __init__(self):
        self.graph = Neo4jService(uri="bolt://localhost:7687",
                        user="neo4j",
                        password="00000000")
        
    def search(self, start_node_name: str, max_depth: int = 2, max_node_num = 20) -> Dict[str, Any]:
        nodes_list: List[list] = []
        relations_list: List[list] = []

        if start_node_name is None or max_depth < 0:
            return []

        # 获取起点
        start_node = self.fuzzy_search_node(start_node_name)
        if not start_node:
            return []

        visited_node = set()
        visited_rel = set()
        queue = deque([(start_node,0)])
        visited_node.add(start_node)

        while queue:
            nodes = []
            relations = []
            node, depth = queue.popleft()
            if depth < max_depth:
                nodes.append(node)
                neighbor_nodes, relations = self.get_neignbors(node)
                for neighbor_node in neighbor_nodes:
                    if neighbor_node not in visited_node:
                        visited_node.add(neighbor_node)
                        queue.append((neighbor_node,depth+1))
                        nodes.append(neighbor_node)
                for relation in relations:
                    if relation not in visited_rel:
                        visited_rel.add(relation)
                        relations.append(relation)
                nodes_list.append(nodes)
                relations_list.append(relations)
                depth +=1
        result = []
        for i, nodes in enumerate(nodes_list):
            nodes_context = "\n".join([json.dumps(self.graph.node_to_dict(node),ensure_ascii=False) for node in nodes])
            rels_context = "\n".join([json.dumps(self.graph.rel_to_dict(rel),ensure_ascii=False) for rel in relations_list[i]])
            context = nodes_context + "\n" + rels_context
            context = RAGResult(content=context, source=RAGType.KG_RAG)
            result.append(context)
        return result


        
    def fuzzy_search_node(self, node_name:str = None, label:str = None):
        """
        模糊查找节点，node_class为标签，node_name为唯一名称
        """
        return self.graph.fuzzy_get_nodes("name", node_name, label= label)

    def get_node(self, node_name:str = None, label:str = None):
        """
        查找节点，node_class为标签，node_name为唯一名称
        """
        return self.graph.get_node("name", node_name, label = label)


    def get_relationship(self, start_node_name, end_node_name, relation_type: str = None):
        """
        查找关系，节点用name唯一标识，relation_type为关系类型
        """
        return self.graph.get_relationship(
            from_key="name", from_value=start_node_name,
            to_key="name", to_value=end_node_name,
            rel_type=relation_type)

    def get_neignbors(self,node,):
        query = """
            MATCH (n)-[r]-(m)
            WHERE id(n) = $node_id
            RETURN r, m
            """
        results = self.graph.graph.run(query, node_id=node.identity)
        node_list = []
        rel_list = []
        for record in results:
            rel = record["r"]
            rel_list.append(rel)
            related_node = record["m"]
            node_list.append(related_node)
        return node_list,rel_list

        