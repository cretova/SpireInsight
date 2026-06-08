import os
from typing import Any, Dict, List, Optional
from neo4j import GraphDatabase
from config.settings import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE

class Neo4jSearchTool:
    """
    《杀戮尖塔2》知识图谱检索网关。

    兼容对象：
    - entity_resolver: query_node_description
    - ee_tool_aligned: query_relationship_between_entities_structured / query_relationship_between_entities / query_entity_neighborhood
    - search_kb / ea_tool: query_node_description 用于中文名 -> 英文名
    """

    def __init__(self, uri=None, user=None, password=None, database=None):
        self.uri = uri or NEO4J_URI
        self.user = user or NEO4J_USER
        self.password = password or NEO4J_PASSWORD
        self.database = database or NEO4J_DATABASE
        self.driver = None
        self.last_error: Optional[str] = None
        
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self.driver.verify_connectivity()
            print("🌿 [Neo4j 图谱中心] 物理图数据库连接池成功接通。")
        except Exception as exc:
            self.last_error = str(exc)
            print(f"❌ [Neo4j 图谱中心] 连接失败，请检查配置: {exc}")
            self.driver = None

    @classmethod
    def from_env(cls) -> "Neo4jSearchTool":
        return cls()

    def _session(self):
        if not self.driver:
            raise RuntimeError("Neo4j driver 未连接")
        if self.database:
            return self.driver.session(database=self.database)
        return self.driver.session()

    # 让少数下游代码把本类当成原生 driver 时也能工作。
    def session(self, *args, **kwargs):
        if not self.driver:
            raise RuntimeError("Neo4j driver 未连接")
        return self.driver.session(*args, **kwargs)

    def verify_connectivity(self):
        if not self.driver:
            raise RuntimeError(self.last_error or "Neo4j driver 未连接")
        return self.driver.verify_connectivity()

    def close(self):
        if self.driver:
            self.driver.close()

    def health_check(self) -> Dict[str, Any]:
        if not self.driver:
            return {"status": "degraded", "connected": False, "last_error": self.last_error}
        try:
            self.driver.verify_connectivity()
            return {"status": "success", "connected": True, "uri": self.uri, "database": self.database}
        except Exception as exc:
            self.last_error = str(exc)
            return {"status": "error", "connected": False, "last_error": self.last_error}

    @staticmethod
    def _node_payload(node) -> Dict[str, Any]:
        props = dict(node) if node is not None else {}
        labels = list(node.labels) if node is not None else []
        return {
            "labels": labels,
            "properties": props,
            "name_zhs": props.get("name_zhs"),
            "name_eng": props.get("name_eng"),
            "description_zhs": props.get("description_zhs") or props.get("description"),
        }

    def query_node_description(self, name_zhs: str) -> Dict[str, Any]:
        """按中文名/英文名查询节点元数据。"""
        if not self.driver:
            return {"status": "error", "msg": "驱动未连接", "last_error": self.last_error}

        query = """
        MATCH (n)
        WHERE n.name_zhs = $name OR n.name_eng = $name OR n.name = $name
        RETURN n, labels(n) AS labels, properties(n) AS props
        LIMIT 1
        """
        try:
            with self._session() as session:
                record = session.run(query, name=name_zhs).single()
                if not record:
                    return {"status": "not_found", "msg": "图谱中未录入该实体节点", "query": name_zhs}
                node = record["n"]
                payload = self._node_payload(node)
                props = payload["properties"]
                labels = payload["labels"]
                canonical = props.get("name_zhs") or props.get("name") or name_zhs
                return {
                    "status": "success",
                    "label": labels[0] if labels else None,
                    "labels": labels,
                    "name_zhs": canonical,
                    "canonical_name_zhs": canonical,
                    "name_eng": props.get("name_eng") or canonical,
                    "description_zhs": props.get("description_zhs") or props.get("description") or "暂无中文机制详述。",
                    "properties": props,
                }
        except Exception as exc:
            return {"status": "error", "msg": f"查询异常: {exc}"}

    def query_relationship_between_entities_structured(self, name_A: str, name_B: str) -> Dict[str, Any]:
        """返回 A-B 之间 1~3 步最短机制路径的结构化证据。"""
        if not self.driver:
            return {"status": "degraded", "source": "neo4j", "msg": "图数据库未连接，无法验证图谱机制。"}

        cypher_query = """
        MATCH (a), (b)
        WHERE (a.name_zhs = $nameA OR a.name_eng = $nameA OR a.name = $nameA)
          AND (b.name_zhs = $nameB OR b.name_eng = $nameB OR b.name = $nameB)
          AND a <> b
        MATCH p = shortestPath((a)-[*1..3]-(b))
        WHERE NONE(node IN nodes(p)[1..-1]
                   WHERE coalesce(node.name_zhs, '') = 'SlaytheSpire2'
                      OR coalesce(node.name_eng, '') = 'SlaytheSpire2'
                      OR 'Game' IN labels(node))
        RETURN p
        LIMIT 1
        """
        try:
            with self._session() as session:
                record = session.run(cypher_query, nameA=name_A, nameB=name_B).single()
                if not record:
                    return {
                        "status": "not_found",
                        "source": "neo4j",
                        "entity_A": name_A,
                        "entity_B": name_B,
                        "relationship_text": f"在图谱中未发现【{name_A}】与【{name_B}】存在 1-3 步内的有效机制路径。",
                    }

                path = record["p"]
                nodes = list(path.nodes)
                rels = list(path.relationships)
                path_nodes: List[Dict[str, Any]] = []
                path_relationships: List[Dict[str, Any]] = []
                chain_parts: List[str] = []

                for idx, node in enumerate(nodes):
                    props = dict(node)
                    labels = list(node.labels)
                    display_name = props.get("name_zhs") or props.get("name_eng") or props.get("name") or str(node.id)
                    path_nodes.append({"name_zhs": props.get("name_zhs"), "name_eng": props.get("name_eng"), "labels": labels, "properties": props})
                    if idx == 0:
                        chain_parts.append(f"【{display_name}({labels[0] if labels else '未知'})】")
                    if idx < len(rels):
                        rel = rels[idx]
                        rel_props = dict(rel)
                        rel_type = rel.type
                        rel_desc = rel_props.get("description_zhs") or rel_props.get("description") or ""
                        path_relationships.append({"type": rel_type, "properties": rel_props, "description_zhs": rel_desc})
                        chain_parts.append(f"-[{rel_type}{' (' + rel_desc + ')' if rel_desc else ''}]-")
                        next_node = nodes[idx + 1]
                        next_props = dict(next_node)
                        next_labels = list(next_node.labels)
                        next_name = next_props.get("name_zhs") or next_props.get("name_eng") or next_props.get("name") or str(next_node.id)
                        chain_parts.append(f"【{next_name}({next_labels[0] if next_labels else '未知'})】")

                relationship_text = "🌿 发现机制连线：" + "".join(chain_parts)
                return {
                    "status": "success",
                    "source": "neo4j",
                    "entity_A": name_A,
                    "entity_B": name_B,
                    "relationship_text": relationship_text,
                    "path_length": len(rels),
                    "path_nodes": path_nodes,
                    "path_relationships": path_relationships,
                }
        except Exception as exc:
            return {"status": "error", "source": "neo4j", "entity_A": name_A, "entity_B": name_B, "error": str(exc)}

    def query_relationship_between_entities(self, name_A: str, name_B: str) -> str:
        """旧接口：返回人类可读机制路径文本。"""
        result = self.query_relationship_between_entities_structured(name_A, name_B)
        return result.get("relationship_text") or result.get("msg") or result.get("error") or str(result)

    def query_entity_neighborhood(self, entity: str, depth: int = 1, limit: int = 10) -> Dict[str, Any]:
        """查询实体一阶邻域。depth 当前只实际支持 1；保留参数以兼容 ee_tool_aligned。"""
        if not self.driver:
            return {"status": "degraded", "source": "neo4j", "msg": "图数据库未连接。"}

        cypher = """
        MATCH (n)-[r]-(m)
        WHERE n.name_zhs = $entity OR n.name_eng = $entity OR n.name = $entity
        RETURN n, r, m, labels(n) AS n_labels, labels(m) AS m_labels
        LIMIT $limit
        """
        try:
            with self._session() as session:
                records = list(session.run(cypher, entity=entity, limit=int(limit)))
                neighbors: List[Dict[str, Any]] = []
                center_payload = None
                for rec in records:
                    n = rec["n"]
                    m = rec["m"]
                    r = rec["r"]
                    if center_payload is None:
                        center_payload = self._node_payload(n)
                    m_props = dict(m)
                    m_labels = list(m.labels)
                    rel_props = dict(r)
                    neighbors.append(
                        {
                            "neighbor_name_zhs": m_props.get("name_zhs"),
                            "neighbor_name_eng": m_props.get("name_eng"),
                            "neighbor_labels": m_labels,
                            "relationship_type": r.type,
                            "relationship_properties": rel_props,
                            "relationship_description_zhs": rel_props.get("description_zhs") or rel_props.get("description"),
                        }
                    )
                return {
                    "status": "success" if neighbors else "not_found",
                    "source": "neo4j",
                    "entity": entity,
                    "depth": depth,
                    "center": center_payload,
                    "neighbors": neighbors,
                    "count": len(neighbors),
                }
        except Exception as exc:
            return {"status": "error", "source": "neo4j", "entity": entity, "error": str(exc)}
