from langgraph.graph import END, START, StateGraph

from agent.graph.nodes import decompose_node, map_node, revise_question_node, summary_node
from agent.graph.types import State

builder = StateGraph(State)
builder.add_node('revise_question_node', revise_question_node)
builder.add_node('decompose_node', decompose_node)
builder.add_node('map_node', map_node)
builder.add_node('summary_node', summary_node)

builder.add_edge(START, 'revise_question_node')
builder.add_edge('revise_question_node', 'decompose_node')
builder.add_edge('decompose_node', 'map_node')
builder.add_edge('map_node', 'summary_node')
builder.add_edge('summary_node', END)

# Use external Redis-based memory; avoid duplicated graph-level checkpoint memory.
graph = builder.compile()


if __name__ == '__main__':
    import asyncio

    query = '怎么去学校'
    message = {'role': 'user', 'content': query}
    result = asyncio.run(
        graph.ainvoke(
            {
                'messages': [message],
            }
        )
    )
    print(result)
