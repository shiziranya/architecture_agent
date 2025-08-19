from typing import Any, Iterable, Optional, Tuple, Union
from app.tool.base import BaseTool
from app.tool.tool_result import ToolResult
from app.tool.exceptions import ToolError
import networkx as nx
from pathlib import Path
import os
import time

import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus']=False 




class ShowGraphTool(BaseTool):
    """
    展示图结构。

    参数:
        node_list: 节点列表，例如 ["A", "B", "C"]。
        rel_list: 边关系列表。每条边可为 (src, dst) 或 (src, dst, label)。
        directed: 是否为有向图，默认 False。
        layout: 布局算法，可选: "spring"、"kamada_kawai"、"circular"、"shell"、"random"、"spectral"、"planar"。
        with_labels: 是否显示节点标签。
        node_size: 节点尺寸。
        figsize: 画布尺寸 (width, height)。
        dpi: 保存或显示的分辨率。
        save_path: 若提供则保存到文件路径，否则弹窗显示。
        title: 图标题。

    说明:
        - 若 rel_list 的三元组提供第三个元素，将作为边的 label 展示。
        - 若本地未安装 networkx/matplotlib，将回退为在控制台打印结构。
    """
    name: str = "show_graph_tool"
    description: str = (
        "Visualize a graph given node_list and rel_list. Saves an image to file and returns the file path. "
        "Edges can be [src, dst] or [src, dst, label]."
    )
    parameters: dict = {
        "type": "object",
        "properties": {
            "node_list": {
                "type": "array",
                "description": "(required) List of node identifiers (strings or numbers).",
                "items": {"type": ["string", "number"]},
            },
            "rel_list": {
                "type": "array",
                "description": "(required) Edge list. Each edge is [src, dst] or [src, dst, label].",
                "items": {
                    "type": "array",
                    "items": {"type": ["string", "number"]},
                    "minItems": 2,
                },
            },
            "directed": {
                "type": "boolean",
                "description": "(optional) Whether the graph is directed. Default false.",
                "default": False,
            },
            "layout": {
                "type": "string",
                "description": "(optional) Layout: spring|kamada_kawai|circular|shell|random|spectral|planar.",
                "default": "spring",
            },
            "with_labels": {
                "type": "boolean",
                "description": "(optional) Show node labels. Default true.",
                "default": True,
            },
            "node_size": {
                "type": "integer",
                "description": "(optional) Node size. Default 600.",
                "default": 600,
            },
            "figsize": {
                "type": "array",
                "description": "(optional) Figure size [width, height]. Default [8, 6].",
                "items": {"type": "number"},
                "default": [8, 6],
            },
            "dpi": {
                "type": "integer",
                "description": "(optional) DPI for the figure. Default 150.",
                "default": 150,
            },
            "save_path": {
                "type": "string",
                "description": "(optional) File path to save the image. If omitted, a path will be auto-generated.",
            },
            "title": {
                "type": "string",
                "description": "(optional) Figure title.",
            },
        },
        "required": ["node_list", "rel_list"],
    }

    async def execute(
        self,
        node_list: list[Any],
        rel_list: list[list[Any]],
        directed: bool = False,
        layout: str = "spring",
        with_labels: bool = True,
        node_size: int = 600,
        figsize: list[float] | tuple[float, float] = (8, 6),
        dpi: int = 150,
        save_path: Optional[str] = None,
        title: Optional[str] = None,
    ) -> ToolResult:
        # 规范化边格式
        normalized_edges: list[tuple[Any, Any, Optional[Any]]] = []
        for e in rel_list:
            if not isinstance(e, (list, tuple)) or len(e) < 2:
                continue
            if len(e) == 2:
                u, v = e
                normalized_edges.append((u, v, None))
            else:
                u, v, label = e[0], e[1], e[2]
                normalized_edges.append((u, v, label))

        # 生成保存路径
        if save_path is None:
            out_dir = Path("outputs")
            out_dir.mkdir(parents=True, exist_ok=True)
            timestamp = int(time.time())
            save_path = str(out_dir / f"show_graph_{timestamp}.png")
        else:
            Path(os.path.dirname(save_path) or ".").mkdir(parents=True, exist_ok=True)

        # 构建与绘制
        try:
            graph = nx.DiGraph() if directed else nx.Graph()
            graph.add_nodes_from(node_list)

            for u, v, label in normalized_edges:
                if label is None:
                    graph.add_edge(u, v)
                else:
                    graph.add_edge(u, v, label=label)

            layout_key = (layout or "spring").lower()
            try:
                if layout_key in ("spring",):
                    pos = nx.spring_layout(graph, seed=42)
                elif layout_key in ("kamada_kawai", "kk", "kamada"):
                    pos = nx.kamada_kawai_layout(graph)
                elif layout_key in ("circular", "circle"):
                    pos = nx.circular_layout(graph)
                elif layout_key in ("shell",):
                    pos = nx.shell_layout(graph)
                elif layout_key in ("random",):
                    pos = nx.random_layout(graph)
                elif layout_key in ("spectral",):
                    pos = nx.spectral_layout(graph)
                elif layout_key in ("planar",):
                    pos = nx.planar_layout(graph)
                else:
                    pos = nx.spring_layout(graph, seed=42)
            except Exception:
                # 个别布局可能要求图满足特定性质，失败时回退到 spring
                pos = nx.spring_layout(graph, seed=42)

            fig, ax = plt.subplots(
                figsize=tuple(figsize) if isinstance(figsize, list) else figsize,
                dpi=dpi,
            )

            node_kwargs = dict(node_size=node_size, node_color="#90caf9", edgecolors="#0d47a1")
            edge_kwargs = dict(width=1.6, alpha=0.8, edge_color="#78909c")
            label_kwargs = dict(font_size=10)

            nx.draw_networkx_nodes(graph, pos, ax=ax, **node_kwargs)
            nx.draw_networkx_edges(graph, pos, ax=ax, arrows=directed, **edge_kwargs)

            if with_labels:
                nx.draw_networkx_labels(graph, pos, ax=ax, **label_kwargs)

            edge_labels = {(u, v): data.get("label") for u, v, data in graph.edges(data=True) if "label" in data}
            if edge_labels:
                nx.draw_networkx_edge_labels(graph, pos, ax=ax, edge_labels=edge_labels, font_size=9, label_pos=0.5)

            if title:
                ax.set_title(title)

            ax.axis("off")
            fig.tight_layout()

            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
        except Exception as e:
            raise ToolError(f"show_graph failed: {e}") from e

        return ToolResult(output=save_path)
