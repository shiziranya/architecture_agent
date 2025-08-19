from app.tool.base import BaseTool
from typing import Any, Optional, List, Dict
from app.agent.base import BaseAgent

class TaskManage(BaseTool):
    name:str = "TaskManage"
    description:str = "This tool can assign tasks to other members of the team"
    parameters: dict

    #team_member
    member_list: List[str] 
    member_map: Dict[str,BaseAgent]

    def __init__(self, member:List[BaseAgent]):
        self.member_map = {agent.name:agent for agent in member}
        self.member_list = [agent.name for agent in member]
        self.parameters = {
        "type": "object",
        "properties": {
            "id": {
                "type": "integer",
                "description": "The unique index or ID of the task to assign."
            },
            "member_name": {
                "type": "string",
                "enum": self.member_list,
                "description": "The name of the team member who will receive the task.",
            },
            "task":{
                "type":"string",
                "description": "The content or description of the task to be assigned."
            }
        },
        "required": ["id", "member_name", "task"]
    }
 
    async def execute(self, id: int, 
                      member_name: str,
                      task:str)->Any:
        member = self.member_map.get(member_name)
        if not member:
            return "Member not found"  
        return await member.run(task)
        
        