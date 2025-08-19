from workflow.base import BaseWorkflow
from typing import Optional, List, Dict,Union
from app.agent.base import BaseAgent


class ArchitectureCompany(BaseWorkflow):
    def __init__(self,  agents:Union[BaseAgent,Dict[str,BaseAgent],List[BaseAgent]] = [],
                 **data):
        


