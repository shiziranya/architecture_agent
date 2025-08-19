"""管理所有的工具"""
from app.tool.base import BaseTool
from typing import Optional, List,Dict,Any
from app.tool.tool_result import ToolResult,ToolFailure

class ToolCollection:
    tools:List[BaseTool]
    tool_map: dict[str, BaseTool]

    def __init__(self, *tools) -> None:
        self.tools = tools
        self.tool_map = {tool.name : tool for tool in tools}

    def __iter__(self):
        "输出工具列的生成器"
        return iter(self.tools)
    
    def to_params(self) -> List[Dict[str,Any]]:
        return [tool.to_param() for tool in self.tools]
    
    async def execute(self,*,tool_name:str, tool_input:Dict[str,Any] = None)-> ToolResult:
        tool = self.tool_map.get(tool_name)
        if not tool:
            return ToolFailure(error = f"tool's name: {tool_name} is invalid")
        try:
            result = await tool(**tool_input)
            return result
        except Exception as e:
            return ToolFailure(error = str(e))
        
    def get_tool(self, name:str)-> BaseTool:
        return self.tool_map.get(name)
    
    def add_tool(self, tool: BaseTool) -> "ToolCollection":
        self.tools.append(tool)
        self.tool_map[tool.name] = tool
        return self
    
    def add_tools(self, tools: List[BaseTool]) -> "ToolCollection":
        for tool in tools:
            self.add_tool(tool)
        return self

        