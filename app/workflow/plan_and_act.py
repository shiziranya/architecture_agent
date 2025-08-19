from app.workflow.base import BaseWorkflow
from app.agent.base import BaseAgent
from app.tool.planning import PlanningTool
from app.logger import logger
from typing import Union,Dict,List



class PlanAndActFlow(BaseWorkflow):
    def __init__(self,
                 agents:Union[BaseAgent,Dict[str,BaseAgent],List[BaseAgent]],
                 **data):
        super().__init__(agents,**data)
        
    async def run(self, input_text:str)-> str:
        planning_agent = self.agents.get("planning_agent")
        try:
            #Create a initial plan
            if input_text:
                await planning_agent.run(input_text)

            result = []
            while 1:
                step_info = await planning_agent.get_current_step_info()
                if step_info is None: #所有步骤完成后终止循环
                    break
                
                step_text = step_info["text"]
                step_prompt:str = f"""
                    CURRENT PLAN STATUS:
                    {planning_agent.get_plan_text()}

                    YOUR CURRENT TASK:
                    You are now working on step {planning_agent.current_step_id}: "{step_text}"

                    Please execute this step using the appropriate tools. When you're done, provide a summary of what you accomplished.
                    """
                #TODO: agent匹配，匹配合适的agent完成任务
                step_result = await self.agents.get("toolcall_agent").run(step_prompt)
                result.append(step_result)
            return "\n".join(result)
        
        except Exception as e:
            logger.error(f"Error:{str(e)}")
            return f"Execution failed: {str(e)}"
        

        
