from typing import Union, List, Tuple, Optional

from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.prompts import PromptTemplate


def append_prompt_template(system_prompt: str, messages: Union[List[AnyMessage], AnyMessage]) -> List[AnyMessage]:
    if not isinstance(messages, List):
        messages = [messages]
    return [HumanMessage(content=system_prompt)] + messages


def inject_prompt_template(system_prompt: str, variables: dict) -> List[AnyMessage]:
    system_prompt = PromptTemplate(
        input_variables=variables.keys(),
        template=system_prompt
    ).format(**variables)
    return [HumanMessage(content=system_prompt)]   # 改为humanmessage,兼容Gemini


async def parser_history_current_message(messages: Union[List[AnyMessage], AnyMessage]) -> Tuple[Optional[List[dict]], str]:
    # 首先判断以下是否有历史记录
    if len(messages) == 1:
        return None, messages[-1].content
    else:
        hist_msg = []
        for msg in messages[:-1]:  # 历史记录
            if isinstance(msg, HumanMessage):
                hist_msg.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                hist_msg.append({"role": "ai", "content": msg.content})
            elif isinstance(msg, SystemMessage):
                hist_msg.append({"role": "system", "content": msg.content})
            elif isinstance(msg, ToolMessage):
                hist_msg.append({"role": "tool", "content": msg.content})
            else:
                print("没有这种类型的消息:", type(msg))
        return hist_msg, messages[-1].content
