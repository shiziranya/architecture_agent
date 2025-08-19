
from typing import Dict, List, Literal,Optional,Union,Any

from pydantic import BaseModel,Field
from app.schema import ToolCall


class Message(BaseModel):
    role: Literal["system","user","assistant","tool"] = Field(...)
    content: Optional[str] = Field(default=None)
    tool_calls: Optional[List[ToolCall]] = Field(default= None)
    name: Optional[str] = Field(default=None)
    tool_call_id:Optional[str] = Field(default=None)

    def __add__(self,other)->List["Message"]:
        if isinstance(other,list):
            return [self] + other
        elif  isinstance(other,Message):
            return [self, other]
        else:
            raise TypeError(f"unsupported operand type(s) for +: '{type(self).__name__}' and '{type(other).__name__}'")
        
    def __radd__(self, other) -> List["Message"]:
        """支持 list + Message 的操作"""
        if isinstance(other, list):
            return other + [self]
        else:
            raise TypeError(
                f"unsupported operand type(s) for +: '{type(other).__name__}' and '{type(self).__name__}'"
            )

    def to_dict(self)->dict:
        """转化消息为字典格式"""
        msg = {"role": self.role}
        if self.content is not None:
            msg["content"] = self.content
        if self.tool_calls is not None:
            msg["tool_calls"] = self.tool_calls
        if self.name is not None:
            msg["name"] = self.name
        if self.tool_call_id is not None:
            msg["tool_call_id"] = self.tool_call_id

        return msg
    
    @classmethod
    def user_message(cls,content:str)->"Message":
        "创建用户信息"
        return cls(role = "user", content = content)
    
    @classmethod
    def system_message(cls,content:str)->"Message":
        "创建系统消息"
        return cls(role = "system",content = content)
    
    @classmethod
    def assistant_message(cls,content:str)->"Message":
        "创建助手信息"
        return cls(role = "assistant",content = content)
    
    @classmethod
    def tool_message(cls,content:str,
                     name,tool_call_id:str) ->"Message":
        "创建工具调用信息"
        return cls(role = "tool",content = content,name = name,tool_call_id = tool_call_id)

    @classmethod
    def from_tool_calls(
        cls, tool_calls: List[Any], content: Union[str, List[str]] = "", **kwargs
    ):
        """Create ToolCallsMessage from raw tool calls.

        Args:
            tool_calls: Raw tool calls from LLM
            content: Optional message content
        """
        formatted_calls = [
            {"id": call.id, "function": call.function.model_dump(), "type": "function"}
            for call in tool_calls
        ]
        return cls(
            role="assistant", content=content, tool_calls=formatted_calls, **kwargs
        )