from abc import ABC,abstractmethod
from typing import Optional, List, Dict,Union
from pydantic import BaseModel
from app.agent.base import BaseAgent

class BaseWorkflow(ABC,BaseModel):
    agents:Dict[str,BaseAgent]

    def __init__(self,
                 agents:Union[BaseAgent,Dict[str,BaseAgent],List[BaseAgent]],
                 **data):
        if isinstance(agents,BaseAgent):
            self.agents = {"default":agents}
        elif isinstance(agents,Dict):
            self.agents = agents
        elif isinstance(agents,List):
            self.agents = {agent.name: agent for i,agent in enumerate(agents)}
        else:
            raise ValueError(f"Invalid agents type: {type(agents)}")
        super().__init__(**data)
            
    def get_agent(self,name:str) -> BaseAgent:
        return self.agents.get(name)
    
    def add_agent(self,name:str,agent:BaseAgent):
        self.agents[name] = agent

    def remove_agent(self,name:str):
        del self.agents[name]

    def get_all_agents(self) -> Dict[str,BaseAgent]:
        return self.agents

    @abstractmethod
    async def run(self,input_text:str):
        """运行工作流，需要重构"""

