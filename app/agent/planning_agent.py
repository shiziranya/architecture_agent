from app.agent.base import BaseAgent
from typing import Optional,Literal,List
from app.llm import LLM
from app.memory.memory import Memory
from app.schema import AgentState
from pydantic import Field
from app.tool import ToolCollection, PlanningTool
from app.memory.message import Message
from app.schema import ToolCall
from app.logger import logger
import json
import time



class PlanningAgent(BaseAgent):
    name:str = "planning_agent"
    description: str = "A versatile agent that uses planning tool to plan"
    system_prompt: str = "You are a planning assistant. Your task is to create a detailed plan with clear steps.Create a detailed plan to accomplish user task"

    llm:LLM = Field(default_factory=LLM)
    memory:Memory = Field(default_factory=Memory)
    state: AgentState = Field(default= AgentState.IDLE)

    max_step: int = Field(default=10)
    tool_choices: Literal["none","auto","required"] = "auto"
    tool_calls: List[ToolCall] = Field(default_factory= list)

    #planning
    planning_tool:PlanningTool = PlanningTool()
    available_tools: ToolCollection = ToolCollection(planning_tool)
    active_plan_id: str = Field(default_factory=lambda: f"plan_{int(time.time())}")
    current_step_id: Optional[int] = None



    async def apply(self)->str:
        response = await self.llm.ask_tool(
            system_msgs = [Message.system_message(self.system_prompt)] if self.system_prompt else None,
            messages= self.memory.messages,
            tools= self.available_tools.to_params(),
            tool_choice= self.tool_choices,
        )
        self.tool_calls = response.tool_calls
        thinking = response.content #可能有思考的过程
        if self.tool_calls:
            for call in self.tool_calls:
                if call.function.name == "planning":
                    args = call.function.arguments
                    try:
                        args = json.loads(args or {})
                        args["plan_id"] = self.active_plan_id
                        result = await self.available_tools.execute(tool_name="planning", 
                                        tool_input=args)
                        logger.info(f"plan create result:{result}")
                        
                    except Exception as e:
                        logger.error(f"Failed to execute planning: {e}")

        else:
            # If execution reached here, create a default plan
            logger.warning("Creating default plan")

            # Create default plan using the ToolCollection
            result = await self.planning_tool.execute(
                **{
                    "command": "create",
                    "plan_id": self.active_plan_id,
                    "title": "default plan",
                    "steps": ["Analyze request", "Execute task", "Verify results"],
                }
            )

        self.memory.add_message(result)
        return result

        
            
    async def get_current_step_info(self) -> Optional[dict]:
        current_plan = self.planning_tool.plans[self.active_plan_id]
        steps = current_plan.get("steps",[])
        step_statuses = current_plan.get("step_statuses", [])
        for i,step in enumerate(steps):
            status = step_statuses[i]
            if status in ["not_started","in_progress"]:
                step_info = {"text": step}
                try:
                    await self.planning_tool.execute(
                        command= "mark_step",
                        plan_id= self.active_plan_id,
                        step_index= i,
                        step_status= "in_progress"
                    )
                except Exception as e:
                    logger.warning(f"Error marking step as in_progress:{e}")
                self.current_step_id = i
                return step_info
        self.current_step_id = None
        return None

    async def get_plan_text(self)->str:
        try:
            result = self.planning_tool.execute(
                command= "get",
                plan_id= self.active_plan_id
            )
        except Exception as e:
            logger.warning("Error getting plan: {e}")