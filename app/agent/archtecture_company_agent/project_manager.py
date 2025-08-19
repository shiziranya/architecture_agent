from app.agent.toolcall import ToolsCallAgent
from app.agent.base import BaseAgent
from typing import List,Dict
from app.tool import ToolCollection,Terminate,CreateChatCompletion
from app.tool.architecture_company_tools import TaskManage
from app.schema import ToolCall
from app.prompt.architecture_company import PROJECT_MANAGER_SYSTEM_PROMPT
from pydantic import Field


class ProjectManager(ToolsCallAgent):
    name:str = "ProjectManager"
    description:str = "A project manager agent that can manage projects and tasks in the architecture company"

    #team_member
    member_list: List[str] 
    
    system_prompt: str = PROJECT_MANAGER_SYSTEM_PROMPT
    available_tools: ToolCollection = ToolCollection(Terminate(),CreateChatCompletion())

    def __init__(self,member:List[BaseAgent]):
        self.member_list = [agent.name for agent in member]
        self.available_tools.add_tool(TaskManage(member))

    

        
        
