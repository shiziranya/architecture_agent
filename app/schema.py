from enum import Enum
from typing import Dict, List, Literal,Optional,Union

from pydantic import BaseModel,Field

class AgentState(str,Enum):
    """Agent execution states"""

    IDLE = "IDLE"
    RUNNING = "RUNNING"
    FINISHED = "FINISHED"
    ERROR = "ERROR"

class Function(BaseModel):
    name:str
    arguments: str

class ToolCall(BaseModel):
    """Represents a tool/function call in a message"""

    id: str
    type: str = "function"
    function: Function


