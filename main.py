import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import redis
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.graph.build import graph
from utils import create_openai_llm

redis_client = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)

# Short-term memory controls
MAX_CONTEXT_MESSAGES = 20
SHORT_TERM_TOKEN_BUDGET = 3200
SUMMARY_TRIGGER_MESSAGES = 36
SUMMARY_TRIGGER_TOKENS = 4200
SUMMARY_KEEP_RECENT_MESSAGES = 12
SUMMARY_MAX_CHARS = 1600

logger = logging.getLogger(__name__)
memory_llm = create_openai_llm(temperature=0)

app = FastAPI()
current_dir = Path(__file__).parent
static_dir = current_dir / 'front' / 'static'
static_dir.mkdir(parents=True, exist_ok=True)
app.mount('/static', StaticFiles(directory=str(static_dir)), name='static')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


class QueryRequest(BaseModel):
    query: str
    image: Optional[str] = None


def _session_now() -> float:
    return time.time()


def _extract_text_from_content(content: Any) -> str:
    if content is None:
        return ''

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                item_type = item.get('type')
                if item_type == 'text':
                    parts.append(str(item.get('text', '')))
                elif item_type == 'image_url':
                    parts.append('[image]')
            elif isinstance(item, str):
                parts.append(item)
        return '\n'.join([p for p in parts if p])

    if isinstance(content, dict):
        text = content.get('text')
        if text:
            return str(text)

    return str(content)


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 1

    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    # Rough token estimate: ASCII ~= 4 chars/token, CJK ~= 1 char/token.
    return max(1, ascii_chars // 4 + non_ascii_chars)


def _estimate_message_tokens(message: Dict[str, Any]) -> int:
    role = str(message.get('role', 'user'))
    content = _extract_text_from_content(message.get('content'))
    return _estimate_text_tokens(content) + _estimate_text_tokens(role) + 4


def _estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    return sum(_estimate_message_tokens(msg) for msg in messages)


def _parse_llm_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and 'text' in item:
                parts.append(str(item['text']))
            elif isinstance(item, str):
                parts.append(item)
        return '\n'.join(parts).strip()
    return str(content).strip()


def _normalize_session(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    now = _session_now()
    session = raw or {}

    history = session.get('history')
    if not isinstance(history, list):
        history = []

    working_history = session.get('working_history')
    if not isinstance(working_history, list) or not working_history:
        working_history = history[-SUMMARY_TRIGGER_MESSAGES:]

    rolling_summary = session.get('rolling_summary')
    if not isinstance(rolling_summary, str):
        rolling_summary = ''

    last_active = session.get('last_active', now)

    return {
        'history': history,
        'working_history': working_history,
        'rolling_summary': rolling_summary,
        'last_active': last_active,
    }


def _load_session(session_id: str) -> Dict[str, Any]:
    raw_session_data = redis_client.get(session_id)
    if not raw_session_data:
        return _normalize_session(None)

    try:
        decoded = json.loads(raw_session_data)
    except json.JSONDecodeError:
        logger.warning('Invalid session payload for %s, resetting.', session_id)
        return _normalize_session(None)

    return _normalize_session(decoded)


def _save_session(session_id: str, session: Dict[str, Any]) -> None:
    redis_client.set(session_id, json.dumps(session, ensure_ascii=False))


def _build_summary_message(summary: str) -> Optional[Dict[str, Any]]:
    clean_summary = summary.strip()
    if not clean_summary:
        return None

    return {
        'role': 'system',
        'content': [
            {
                'type': 'text',
                'text': f'Conversation memory summary:\n{clean_summary}',
            }
        ],
    }


def _build_short_term_messages(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    working_history: List[Dict[str, Any]] = session.get('working_history', [])
    summary_message = _build_summary_message(session.get('rolling_summary', ''))

    available_budget = SHORT_TERM_TOKEN_BUDGET
    if summary_message:
        available_budget -= _estimate_message_tokens(summary_message)
    available_budget = max(300, available_budget)

    selected: List[Dict[str, Any]] = []
    used_tokens = 0

    for msg in reversed(working_history):
        msg_tokens = _estimate_message_tokens(msg)
        if selected and (len(selected) >= MAX_CONTEXT_MESSAGES or used_tokens + msg_tokens > available_budget):
            break
        selected.append(msg)
        used_tokens += msg_tokens

    selected.reverse()

    # Guarantee latest user input is always in short-term memory.
    if working_history and (not selected or selected[-1] is not working_history[-1]):
        selected.append(working_history[-1])
        if len(selected) > MAX_CONTEXT_MESSAGES:
            selected = selected[-MAX_CONTEXT_MESSAGES:]

    context: List[Dict[str, Any]] = []
    if summary_message:
        context.append(summary_message)
    context.extend(selected)
    return context


def _format_messages_for_summary(messages: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for msg in messages:
        role = str(msg.get('role', 'user'))
        text = _extract_text_from_content(msg.get('content')).strip().replace('\n', ' ')
        if not text:
            continue
        lines.append(f'{role}: {text[:600]}')

    return '\n'.join(lines)


async def _update_rolling_summary(existing_summary: str, messages_to_summarize: List[Dict[str, Any]]) -> str:
    history_block = _format_messages_for_summary(messages_to_summarize)
    if not history_block:
        return existing_summary

    summary_prompt = (
        'You are a conversation memory compressor.\n'
        'Compress the dialogue into durable facts and user preferences for future turns.\n'
        'Keep only stable facts, unresolved tasks, constraints, and decisions.\n'
        'Do not include greetings or transient small talk.\n'
        'Output concise Chinese bullet-like lines (plain text only).\n\n'
        f'Existing summary:\n{existing_summary or "(empty)"}\n\n'
        f'New conversation chunk:\n{history_block}\n\n'
        'Return the merged updated summary only.'
    )

    try:
        response = await memory_llm.ainvoke(summary_prompt)
        merged_summary = _parse_llm_content(response.content)
        if not merged_summary:
            return existing_summary
        return merged_summary[:SUMMARY_MAX_CHARS]
    except Exception:
        logger.exception('Rolling summary update failed.')
        return existing_summary


async def _maybe_roll_summary(session: Dict[str, Any]) -> None:
    working_history: List[Dict[str, Any]] = session.get('working_history', [])
    if not working_history:
        return

    over_message_limit = len(working_history) > SUMMARY_TRIGGER_MESSAGES
    over_token_limit = _estimate_messages_tokens(working_history) > SUMMARY_TRIGGER_TOKENS
    if not (over_message_limit or over_token_limit):
        return

    split_index = len(working_history) - SUMMARY_KEEP_RECENT_MESSAGES
    if split_index <= 0:
        return

    old_chunk = working_history[:split_index]
    session['rolling_summary'] = await _update_rolling_summary(
        session.get('rolling_summary', ''),
        old_chunk,
    )
    session['working_history'] = working_history[split_index:]


@app.get('/')
async def serve_index():
    index_file = static_dir / 'index.html'
    if not index_file.exists():
        return HTMLResponse(content='<h1>找不到 index.html</h1>', status_code=404)
    return FileResponse(index_file)


@app.post('/query/stream')
async def query_stream(request: QueryRequest, session_id: str = Query(...)):
    session = _load_session(session_id)
    full_history: List[Dict[str, Any]] = session['history']
    working_history: List[Dict[str, Any]] = session['working_history']

    message_content: List[Dict[str, Any]] = []
    if request.query:
        message_content.append({'type': 'text', 'text': request.query})
    else:
        message_content.append({'type': 'text', 'text': '请分析这张图片。'})

    if request.image:
        message_content.append(
            {
                'type': 'image_url',
                'image_url': {'url': request.image},
            }
        )

    user_message = {'role': 'user', 'content': message_content}
    full_history.append(user_message)
    working_history.append(user_message)

    session['last_active'] = _session_now()
    _save_session(session_id, session)
    redis_client.sadd('session_ids', session_id)

    state = {'messages': _build_short_term_messages(session)}
    config = {'configurable': {'thread_id': session_id}}

    async def event_generator():
        full_response = ''

        try:
            async for event in graph.astream_events(state, config=config):
                if event.get('event') != 'on_chain_stream':
                    continue

                chunk = event.get('data', {}).get('chunk')
                node_name = event.get('metadata', {}).get('langgraph_node', '')
                if node_name != 'summary_node' or not isinstance(chunk, dict):
                    continue

                messages = chunk.get('messages')
                if not messages:
                    continue

                token = messages[0].content
                if isinstance(token, list):
                    token = ''.join(m.get('text', '') for m in token if isinstance(m, dict) and m.get('type') == 'text')

                if token:
                    full_response += token
                    yield f"data: {json.dumps({'content': token}, ensure_ascii=False)}\n\n"
        except Exception:
            logger.exception('Graph streaming failed for session %s.', session_id)
            yield f"data: {json.dumps({'content': '系统繁忙，请稍后再试。'}, ensure_ascii=False)}\n\n"

        if full_response:
            assistant_message = {
                'role': 'assistant',
                'content': [{'type': 'text', 'text': full_response}],
            }
            session['history'].append(assistant_message)
            session['working_history'].append(assistant_message)
            await _maybe_roll_summary(session)

        session['last_active'] = _session_now()
        _save_session(session_id, session)
        yield 'data: [DONE]\n\n'

    return StreamingResponse(event_generator(), media_type='text/event-stream')


@app.get('/sessions')
async def get_sessions():
    session_ids = redis_client.smembers('session_ids')
    return {'sessions': list(session_ids)}


@app.get('/session/{session_id}')
async def get_session_history(session_id: str):
    session = _load_session(session_id)
    return {
        'history': session.get('history', []),
        'rolling_summary': session.get('rolling_summary', ''),
        'working_history': session.get('working_history', []),
        'last_active': session.get('last_active'),
    }


@app.delete('/session/{session_id}')
async def delete_session(session_id: str):
    deleted = redis_client.delete(session_id)
    redis_client.srem('session_ids', session_id)
    if deleted == 1:
        return {'status': 'success', 'message': f'会话 {session_id} 删除成功'}
    return {'status': 'fail', 'message': f'会话 {session_id} 不存在或已删除'}
