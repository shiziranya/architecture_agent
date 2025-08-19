from abc import ABC,abstractmethod
from pydantic import BaseModel
from typing import Any, Optional


class BaseTool(ABC,BaseModel):
    name:str
    description:str
    parameters:Optional[dict] = None

    class Config:
        arbitrary_types_allowed = True

    async def __call__(self, **kwargs) -> Any:
        return await self.execute(**kwargs)
    
    @abstractmethod
    async def execute(self)->Any:
        "Tool 的具体执行"

    def to_param(self)->dict:
        "转化为function call的格式"
        return {"type":"function",
                "function":{
                    "name":self.name,
                    "description":self.description,
                    "parameters":self.parameters}}


