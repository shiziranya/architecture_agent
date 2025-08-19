from enum import Enum
from typing import Dict, List, Literal,Optional,Union

from pydantic import BaseModel,Field
from app.memory.message import Message

class Memory(BaseModel):
    messages : List[Message] = Field(default_factory=list)
    max_messages: int = Field(default=100)

    def add_message(self,msg: Message)->None:
        "添加记忆"
        self.messages.append(msg)
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]

    def add_messages(self,msgs:List[Message])->None:
        "添加多条信息"
        self.messages.extend(msgs)


    def clear(self)->None:
        "清除所有记忆"
        self.messages.clear()

    def get_recent_message(self,n:int)->List[Message]:
        "获取最近n条消息"
        return self.messages[-n:]
    
    def to_dict_message_list(self):
        return [msg.to_dict() for msg in self.messages]