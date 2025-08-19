from typing import Dict, List, Literal,Optional,Union

from openai import APIError,AsyncOpenAI,AuthenticationError,OpenAIError,RateLimitError,AsyncAzureOpenAI

from tenacity import retry, stop_after_attempt, wait_random_exponential

from app.config import LLMSettings, config
from app.logger import logger  # Assuming a logger is set up in your app
from app.memory.message import Message

class LLM:
    _instances: Dict[str,"LLM"] = {}

    def __new__(cls,config_name:str = "default",
                llm_config:Optional[LLMSettings] = None):
        if config_name not in cls._instances:
            instance = super().__new__(cls)
            instance.__init__(config_name,llm_config)
            cls._instances[config_name] = instance

        return cls._instances[config_name]
    
    def __init__(self,
                 config_name:str = "default",
                 llm_config:Optional[LLMSettings] = None):
        
        if not hasattr(self,"client"):#self是否具有“client”属性，判断self是否已经初始化
            llm_config = llm_config or config.llm
            llm_config = llm_config.get(config_name, llm_config["default"])

            self.model = llm_config.model
            self.base_url = llm_config.base_url
            self.api_key = llm_config.api_key
            self.max_tokens = llm_config.max_tokens
            self.temperature = llm_config.temperature
            self.api_type = llm_config.api_type
            self.api_version = llm_config.api_version

            if self.api_type == "azure":
                self.client = AsyncAzureOpenAI(
                    base_url=self.base_url,
                    api_key=self.api_key,
                    api_version=self.api_version
                )
            else:
                self.client = AsyncOpenAI(
                api_key=self.api_key, base_url=self.base_url
            )

    @staticmethod
    def format_messages(messages:List[Union[dict,Message]])->List[dict]:
        formatted_messages = []
        for msg in messages:
            if isinstance(msg,dict):
                formatted_messages.append(msg)
            elif isinstance(msg, Message):
                formatted_messages.append(msg.to_dict())
            else:
                raise TypeError(f"Unsupported message type: {type(msg)}")
            
        return formatted_messages

    

    @retry(wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6)) #自动重试
    async def ask(
            self,
            messages: List[Union[dict,Message]],
            system_msgs: Optional[List[Union[dict,Message]]]= None,
            stream: bool = True,
            temperature: Optional[float] = None
    )->str:
        try:
            if system_msgs:
                system_msgs = self.format_messages(system_msgs)
                messages = system_msgs + self.format_messages(messages)
                print(messages)

            else:
                messages = self.format_messages(messages)

            if not stream:
                #非流式输出
                response = await self.client.chat.completions.create(
                    model= self.model,
                    messages=messages,
                    max_tokens= self.max_tokens,
                    temperature= temperature or self.temperature,
                    stream=False
                )
                if not response.choices or not response.choices[0].message.content:
                    raise ValueError("Empty or invalid response from LLM")
                
                return response.choices[0].message.content
            
            #流式输出
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=temperature or self.temperature,
                stream=True,
            )

            collected_messages = []
            async for chunk in response:
                chunk_message = chunk.choices[0].delta.content or ""
                collected_messages.append(chunk_message)
                print(chunk_message, end="", flush=True)

            print()  # Newline after streaming
            full_response = "".join(collected_messages).strip()
            if not full_response:
                raise ValueError("Empty response from streaming LLM")
            return full_response
        

        except ValueError as ve:
            logger.error(f"Validation error: {ve}")
            raise
        except OpenAIError as oe:
            logger.error(f"OpenAI API error: {oe}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in ask: {e}")
            raise


    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
    )
    async def ask_tool(
        self,
        messages: List[Union[dict, Message]],
        system_msgs: Optional[List[Union[dict, Message]]] = None,
        timeout: int = 60,
        tools: Optional[List[dict]] = None,
        tool_choice: Literal["none", "auto", "required"] = "auto",
        temperature: Optional[float] = None,
        **kwargs,
    ):
        """
        Ask LLM using functions/tools and return the response.

        Args:
            messages: List of conversation messages
            system_msgs: Optional system messages to prepend
            timeout: Request timeout in seconds
            tools: List of tools to use
            tool_choice: Tool choice strategy
            temperature: Sampling temperature for the response
            **kwargs: Additional completion arguments
            messages：对话消息列表
            system_msgs：可选的前置系统消息
            timeout：请求超时时间（秒）
            tools：待使用的工具列表
            tool_choice：工具选择策略
            temp：响应的采样温度
            **kwargs：其他完成参数

        Returns:
            ChatCompletionMessage: The model's response

        Raises:
            ValueError: If tools, tool_choice, or messages are invalid
            OpenAIError: If API call fails after retries
            Exception: For unexpected errors
        """
        try:
            # Validate tool_choice
            if tool_choice not in ["none", "auto", "required"]:
                raise ValueError(f"Invalid tool_choice: {tool_choice}")

            # Format messages
            if system_msgs:
                system_msgs = self.format_messages(system_msgs)
                messages = system_msgs + self.format_messages(messages)
            else:
                messages = self.format_messages(messages)

            # Validate tools if provided
            if tools:
                for tool in tools:
                    if not isinstance(tool, dict) or "type" not in tool:
                        raise ValueError("Each tool must be a dict with 'type' field")

            # Set up the completion request
            # 使用OpenAI API创建聊天补全
            # model: 使用指定的语言模型(如gpt-3.5-turbo等)
            # messages: 对话历史消息列表
            # temperature: 控制输出的随机性,值越高越随机,使用传入值或默认值 
            # max_tokens: 限制生成的最大token数
            # tools: 可用的工具/函数列表
            # tool_choice: 工具选择策略("none"/"auto"/"required")
            # timeout: API调用超时时间
            # **kwargs: 其他可选参数
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature or self.temperature,
                max_tokens=self.max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                timeout=timeout,
                **kwargs,
            )

            # Check if response is valid
            if not response.choices or not response.choices[0].message:
                print(response)
                raise ValueError("Invalid or empty response from LLM")

            return response.choices[0].message

        except ValueError as ve:
            logger.error(f"Validation error in ask_tool: {ve}")
            raise
        except OpenAIError as oe:
            if isinstance(oe, AuthenticationError):
                logger.error("Authentication failed. Check API key.")
            elif isinstance(oe, RateLimitError):
                logger.error("Rate limit exceeded. Consider increasing retry attempts.")
            elif isinstance(oe, APIError):
                logger.error(f"API error: {oe}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in ask_tool: {e}")
            raise


        