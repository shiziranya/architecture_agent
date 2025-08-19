from app.agent.react import ReActAgent
from app.agent.base import BaseAgent
from app.memory.memory import Memory,Message
from app.schema import AgentState,ToolCall
from app.llm import LLM
from app.logger import logger
from app.prompt.toolcall import SYSTEM_PROMPT,NEXT_STEP_PROMPT
from app.tool import CreateChatCompletion,ToolCollection, Terminate


from abc import ABC,abstractmethod
from pydantic import Field
from typing import Optional,Literal,List,Any
import json

class ReactToolCallAgent(ReActAgent):
    name:str = "toolcall_agent"
    description:Optional[str] = "a agent that can execute tool calls"

    system_prompt: str = SYSTEM_PROMPT
    next_step_prompt:str = NEXT_STEP_PROMPT

    available_tools: ToolCollection = ToolCollection(Terminate(),CreateChatCompletion())
    tool_choices: Literal["none","auto","required"] = "auto"
    special_tool_name: List[str] = Field(default_factory=lambda: [Terminate().name])

    tool_calls: List[ToolCall] = Field(default_factory= list)

    max_step: int = Field(default=30)

    async def think(self):
        """首先llm选择tools，再将thinking和tool_calls的信息加入记忆，再根据模式选择是否进行act"""
        if self.next_step_prompt:
            user_msg = Message.user_message(self.next_step_prompt)
            self.memory.add_message(user_msg)

        response = await self.llm.ask_tool(
            system_msgs = [Message.system_message(self.system_prompt)] if self.system_prompt else None,
            messages= self.memory.messages,
            tools= self.available_tools.to_params(),
            tool_choice= self.tool_choices,
        )

        """工具选择的所有信息：例：[ChatCompletionMessageToolCall(id='call_0_8129d641-2a1a-4b41-94b7-1ce47d1c0de6', 
        function=Function(arguments='{"query":"2025年5月10日深圳天气预报","num_results":1}', name='google_search'), 
        type='function', 
        index=0)]
        """
        self.tool_calls = response.tool_calls
        thinking = response.content #可能有思考的过程

        #打印工具选择信息：
        logger.info(f"{self.name}'s thoughts: {thinking}")
        logger.info(f"{self.name} selected {len(self.tool_calls) if self.tool_calls else 0} tools to use")
        if self.tool_calls:
            logger.info(f"using tools:{[call.function.name for call in self.tool_calls]}")

        try:
            """tool_choices为“none”，即不支持工具调用"""
            if self.tool_choices == "none":
                if self.tool_calls:
                    logger.warning(f"{self.name} tried to use {[call.function.name for call in self.tool_calls]} but available")

                if thinking:
                    self.memory.add_message(Message.assistant_message(thinking))
                return False
            
            """将选择工具的信息记录在记忆中"""
            tool_calls_msg = Message.from_tool_calls(tool_calls= self.tool_calls, content= thinking)
            self.memory.add_message(tool_calls_msg)

            """处理返回值，即是否继续执行Act
                如果没有工具调用：
                    ”auto“: 存在内容，则继续处理内容
                    "required": 继续处理内容"""
            if not self.tool_calls:
                if self.tool_choices == "auto":
                    return bool(thinking)
                if self.tool_choices == "required":
                    return True
            return bool(self.tool_calls)
        
        except Exception as e:
            logger.error(f"{self.name} thinking process error: {e}")
            self.memory.add_message(Message.assistant_message(
                f"Error encountered while processing{e}"
            ))
            return False
        
    async def act(self)->str:
        """逐一执行think中选择的tools，将result加入记忆中，并在过程中判断是否为special_tool"""
        """模式为”required“，但没有tool_calls"""
        if not self.tool_calls:
            if self.tool_choices == "required":
                raise ValueError("Tool calls required but none provided")
            return self.memory.messages[-1].content or "No content or commands to execute"
        
        """执行tools"""
        results= []
        for call in self.tool_calls:
            result = await self.execute_call(call)
            tool_msg = Message.tool_message(content= result,
                                            tool_call_id= call.id,
                                            name = call.function.name)
            self.memory.add_message(tool_msg)
            results.append(result)

            logger.info(f"Funcion: {call.function.name} Result:{result}")
        return "\n".join(results)


    async def execute_call(self,call: ToolCall):
        """处理单条工具调用
        确定工具存在并执行工具，返回观测结果str"""
        #判断call的格式正确
        if not call or not call.function or not call.function.name:
            return "Error: Invalid call format"
        
        #确定工具存在
        name = call.function.name
        if name not in self.available_tools.tool_map:
            return "Error: Unknown tool '{name}'"
        
        try:
            args = json.loads(call.function.arguments or {})
            result = await self.available_tools.execute(tool_name=name, 
                                                  tool_input=args)
            
            observation = (f"Observed output of cmd `{name}` executed:\n{str(result)}"
                if result else f"Cmd `{name}` completed with no output" 
            ) 

            await self._handle_special_tool(name=name,result=result)
            return observation
        
        except json.JSONDecodeError:
            #参数的json解析错误
            logger.error(
                f"The arguments for '{name}' invalid JSON"
            )
            return f"Error: Error parsing arguments for {name}: Invalid JSON format"
        
        except Exception as e:
            #工具执行错误
            error_msg = f"Tool '{name}' encountered a problem: {str(e)}"
            logger.error(error_msg)
            return f"Error: {error_msg}"
        

    async def _handle_special_tool(self,name:str,result:Any):
        """工具为特殊工具时，结束执行循环"""
        if  name.lower() not in [i.lower() for i in self.special_tool_name]:
            return
        logger.info(f"Special tool '{name}' has completed the task")
        self.state = AgentState.FINISHED

    

class ToolsCallAgent(ReactToolCallAgent):
    name:str = "toolcall_agent"
    description: Optional[str]  = "a agent that can execute tool calls in one step"

    system_prompt: str = "You are an agent that can execute tool calls in one step"
    next_step_prompt:str = None  

    max_step: int = Field(default=1)


    
            