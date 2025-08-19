from pydantic import BaseModel, Field
from typing import Any, Dict, Optional


class ToolResult(BaseModel):
    output:Any = Field(None)
    error: Optional[str] = Field(default= None)
    system: Optional[str] = Field(default= None)

    def __bool__(self):
        "检查对象的所有字段（output、error、system）中是否有任何一个字段有值。如果有任何一个字段有值，就返回 True"
        return any(getattr(self, field) for field in self.__fields__)
    
    def __add__(self, other: "ToolResult") -> "ToolResult":
        def combine_field(field:Optional[str],other_field:Optional[str]):
            if field and other_field:
                return field + other_field
            return field or other_field
        
        return ToolResult(output=combine_field(self.output,other.output),
                          error = combine_field(self.error,other.error),
                          system= combine_field(self.system,other.system))
    
    def __str__(self):
        return f"error:{self.error}" if self.error else self.output
    
    def replace(self, **kwargs):
        """Returns a new ToolResult with the given fields replaced."""
        # return self.copy(update=kwargs)
        return type(self)(**{**self.dict(), **kwargs})
    

class CLIResult(ToolResult):
    """A ToolResult that can be rendered as a CLI output."""


class ToolFailure(ToolResult):
    """A ToolResult that represents a failure."""


