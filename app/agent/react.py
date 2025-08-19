from app.agent.base import BaseAgent
from app.memory.memory import Memory
from app.schema import AgentState
from app.llm import LLM
from app.logger import logger

from abc import ABC,abstractmethod
from pydantic import Field
from typing import Optional



class ReActAgent(BaseAgent,ABC):
    name:str = "react_agent"
    description:Optional[str] = None

    system_prompt: Optional[str] = None
    next_step_prompt:Optional[str] = None

    llm:LLM = Field(default_factory=LLM)
    memory:Memory = Field(default_factory=Memory)
    state: AgentState = Field(default= AgentState.IDLE)

    max_step: int = Field(default=10)
    current_step: int = Field(default=0)

    @abstractmethod
    async def think(self)->bool:
        "Process current state and decide next action"
    
    @abstractmethod
    async def act(self)->str:
        "Execute decided actions"


    async def step(self)->str:
        "ReAct执行"
        should_act = await self.think()
        if should_act:
            return await self.act()
        return "Thinking complete, no action needed"

    async def apply(self) -> str:
        results = []
        while self.current_step < self.max_step and self.state != AgentState.FINISHED:
            self.current_step += 1
            logger.info(f"Executing step {self.current_step}/{self.max_step}")
            step_result = await self.step()
            results.append(f"Step {self.current_step}: {step_result}")
            if self.current_step >= self.max_step:
                results.append("Terminated: Reached max steps ({self.max_steps})")

        #TODO:考虑一下只返回对应文档的位置和总结
        return "/n".join(results) if results else "No steps executed"
    
    #TODO: step阻塞情况


    



