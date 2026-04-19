import operator
from typing import Literal, TypedDict, Annotated, Optional, Union, List, Dict, Any
from pydantic import BaseModel
from langgraph.graph.message import MessagesState
from langgraph.graph import END
from pydantic import BaseModel, Field


# TypedDict强制字典中有nxt这个键，Literal固定值的范围
# Pydantic 会自动做字段校验、类型转换
class Router(BaseModel):
    type: Literal["general-query", "action-query", "info-query", "rule-query", "image-search-query"]


class ActionOutput(BaseModel):
    decision: Literal["revise_address", "cancel_order", "end"]
    reason: str
    order_id: str
    customer_id: str
    new_address: Optional[str] = Field(default=None, description="如果是修改地址，这里需要填入新的地址")


class Decompose(BaseModel):
    questions: List[str] = Field(default=[], description="输入问题分解的清晰的子问题")


class RewriteDecomposeOutput(BaseModel):
    revised_question: str = Field(default="", description="改写后的独立问题")
    sub_questions: List[str] = Field(default_factory=list, description="基于改写问题拆分出的子问题列表")


class Q2T(BaseModel):
    questions: str = Field(default=..., description="子问题")
    tool: Literal["cypher_tool", "customer_tool"] = Field(default=..., description="所使用的工具")


class Ques2Tool(BaseModel):
    q2t: List[Q2T] = Field(default=[], description="")


def manage_list(existing: List[str], new: List[str]) -> List[str]:
    # 如果检测到传入了重置信号，直接返回空列表来清空状态
    if new and new == ["__RESET__"]:
        return []
    # 否则执行正常的追加逻辑
    return (existing or []) + (new or [])


class SubAnswer(TypedDict):
    type: Literal["text", "image"]
    content: str


class State(MessagesState):
    sub_questions: List[str]
    sub_answers: Annotated[List[Union[str, SubAnswer]], manage_list]


class SubQuestionState(MessagesState):
    current_sub_question: str


class ShaixuanOutput(BaseModel):
    decision: Literal["True", "False"]


class GuardOutput(BaseModel):
    decision: bool
    reason: str


class ImageQueryOutput(BaseModel):
    product_name: str = Field(description="从用户问题中提取的商品名称")
