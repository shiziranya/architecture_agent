from app.agent.toolcall import ReactToolCallAgent
from app.prompt.search import NEXT_STEP_PROMPT,SYSTEM_PROMPT
from app.schema import ToolCall
from app.tool import ToolCollection,Terminate,CreateChatCompletion,GoogleSearch,BrowserUseTool,DatabaseSearch,ShowGraphTool

from typing import Optional,Literal,List
from pydantic import Field

class SearchAgent(ReactToolCallAgent):
    name:str = "search_agent"
    description:Optional[str] = "A versatile agent that can solve various tasks using multiple tools"

    system_prompt: str= SYSTEM_PROMPT
    next_step_prompt: str = NEXT_STEP_PROMPT

    available_tools: ToolCollection = ToolCollection(Terminate(),CreateChatCompletion(),GoogleSearch(),BrowserUseTool())

class KnowledgeSearchAgent(ReactToolCallAgent):
    name:str = "knowledge_search_agent"
    description:Optional[str] = "A versatile agent that can solve various tasks using multiple tools"

    system_prompt: str= "你是一位全能的建筑设计知识问答助手，致力于通过知识库检索以及网络搜索解决用户提出的问题。你可以调用各种工具，以高效完成复杂请求。"
    next_step_prompt: str = """
        你可以使用以下工具与计算机进行交互：

        BrowserUseTool：打开、浏览并使用网页浏览器。如果要打开本地 HTML 文件，必须提供该文件的绝对路径。

        GoogleSearch：进行网页信息检索。

        DatabaseSearch：知识库检索，你可以通过qurey和关键词检索知识库中的相关知识

        Terminate： 用于任务完成时或助手无法继续执行任务时，终止交互，请务必在执行CreateChatCompletion后执行

        CreateChatCompletion：创建一个具有指定输出格式的结构化完成，用于与用户进行交互

        请根据用户的需求，主动选择最合适的工具或工具组合。对于复杂任务，你可以将问题拆解，并分步骤使用不同工具进行解决。每次使用工具后，请清晰地解释执行结果，并建议下一步操作。
        """

    available_tools: ToolCollection = ToolCollection(Terminate(),CreateChatCompletion(),GoogleSearch(),BrowserUseTool(),DatabaseSearch(),ShowGraphTool())