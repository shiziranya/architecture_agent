from app.llm import LLM
from app.memory.message import Message
from app.agent.search_agent import SearchAgent,KnowledgeSearchAgent
from app.agent.toolcall import ReactToolCallAgent
from app.agent.planning_agent import PlanningAgent
from app.logger import logger
import asyncio



async def main():
    agent = KnowledgeSearchAgent()
    while True:
        try:
            prompt = input()
            await agent.run(request=prompt)

        except Exception as e:
            logger.warning(str(e))

asyncio.run(main())
