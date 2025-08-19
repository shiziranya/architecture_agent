from pydantic import BaseModel, Field, model_validator
from abc import ABC,abstractmethod
from contextlib import asynccontextmanager

from typing import List,Optional,Literal

from app.llm import LLM
from app.memory.memory import Memory
from app.schema import AgentState
from app.memory.message import Message


class BaseAgent(BaseModel,ABC):
    name:str = Field(...)
    description: Optional[str] = Field(None)

    #Prompt
    system_prompt: Optional[str] = Field(None)

    llm:LLM = Field(default_factory=LLM)
    memory:Memory = Field(default_factory=Memory)
    state: AgentState = Field(default= AgentState.IDLE)

    class Config:
        arbitrary_types_allowed = True
        extra = "allow"


    @model_validator(mode="after")
    def initialize_agent(self) -> "BaseAgent":
        """类字段校验后执行该函数
        #初始化LLM和Memory"""
        if self.llm is None or not isinstance(self.llm, LLM):
            self.llm = LLM(config_name=self.name.lower())
        if not isinstance(self.memory, Memory):
            self.memory = Memory()
        return self
    
    @asynccontextmanager
    async def state_context(self,new_state:AgentState):
        "用于安全地Agent的状态转换"
        if not isinstance(new_state,AgentState):
            raise ValueError(f"Invalid state:{new_state}")
        
        previous_state = self.state
        self.state = new_state

        try:
            yield
        except Exception as e:
            self.state = AgentState.ERROR
            raise e
        finally:
            self.state = previous_state

    def update_memory(self,
                      role:Literal["user","system","assistant","tool"],
                      content:str,
                      **kwargs):
        """增加agent的记忆"""
        if role not in ["user","system","assistant","tool"]:
            raise ValueError(f"Unsupported message role:{role}")
        
        message: Message = None
        if role == "user":
            message = Message.user_message(content)
        elif role == "system":
            message = Message.system_message(content)
        elif role == "assistant":
            message == Message.assistant_message(content)
        else:
            message == Message.tool_message(content=content,**kwargs)

        self.memory.add_message(message)

    async def run(self,request:str)->str:
        """运行agent，加载记忆并运行agent逻辑"""
        #只在IDLE状态下进行
        if self.state is not AgentState.IDLE:
            raise RuntimeError(f"Cannot run agent from state: {self.state}")
        
        if request:
            self.update_memory("user",request)


        async with self.state_context(AgentState.RUNNING):
            result = await self.apply()
        return result
    
    @abstractmethod
    async def apply(self)->str:
        "需要重构定义Agent的行为"

    
    


    


        

        

        





    
