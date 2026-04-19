import asyncio
import json
import re
import time
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from langchain_core.messages import AIMessage
from langgraph.types import Command
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from agent.graph.types import (
    ActionOutput,
    Decompose,
    GuardOutput,
    ImageQueryOutput,
    RewriteDecomposeOutput,
    Router,
    State,
    SubAnswer,
    SubQuestionState,
)
from agent.prompts.prompts import *
from agent.prompts.template import inject_prompt_template, parser_history_current_message
from utils import create_openai_llm, full_cypher_validation, get_graph_schema, graph

llm = create_openai_llm()
schema = get_graph_schema()

# ──────────────────────────────────────────────
# 意图分类模型（本地）
# ──────────────────────────────────────────────

label2id = {
    'general-query': 0,
    'info-query': 1,
    'action-query': 2,
    'rule-query': 3,
    'image-search-query': 4,
}
id2label = {v: k for k, v in label2id.items()}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

saved_model_path = './chinese-roberta-wwm-ext'
tokenizer = AutoTokenizer.from_pretrained(saved_model_path)
intent_model = AutoModelForSequenceClassification.from_pretrained(saved_model_path)
intent_model.eval()
intent_model.to(device)


model = SentenceTransformer(
    './Qwen3-Embedding-0.6B',
    model_kwargs={'torch_dtype': torch.bfloat16},
    device=device,
)
model.eval()


def predict(text: str) -> Dict[str, Any]:
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=64)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = intent_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        pred_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_id].item()

    return {'label': id2label[pred_id], 'confidence': confidence}


async def encode_embedding(text: str) -> List[float]:
    embedding = await asyncio.to_thread(model.encode, text, normalize_embeddings=True)
    return embedding.tolist()


async def run_graph_query(query: str, params: Optional[Dict[str, Any]] = None):
    if params is None:
        return await asyncio.to_thread(graph.query, query)
    return await asyncio.to_thread(graph.query, query, params=params)


import redis as _redis_lib

_redis_cache = _redis_lib.Redis(host='localhost', port=6379, db=1, decode_responses=True)

QA_CACHE_TTL_SEC = 3600
QA_CACHE_SIMILARITY_THRESHOLD = 0.92
QA_CACHE_MAX_ENTRIES = 1000
QA_CACHE_INDEX_KEY = 'qa_cache:index'
QA_CACHE_PREFIX = 'qa_cache:entry:'


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


async def _lookup_qa_cache(question: str, intent: str) -> Optional[str]:
    """
    语义搜索缓存。
    """
    try:
        keys = _redis_cache.smembers(QA_CACHE_INDEX_KEY)
        if not keys:
            return None

        # pipeline 批量读取所有 entry，只需 1 次网络往返
        pipe = _redis_cache.pipeline()
        for key in keys:
            pipe.get(f'{QA_CACHE_PREFIX}{key}')
        raw_entries = pipe.execute()

        question_vec = await encode_embedding(question)
        best_score = 0.0
        best_answer = None

        for raw in raw_entries:
            if not raw:
                continue
            entry = json.loads(raw)
            if entry.get('intent') != intent:
                continue
            score = _cosine_similarity(question_vec, entry['embedding'])
            if score > best_score:
                best_score = score
                best_answer = entry['answer']

        if best_score >= QA_CACHE_SIMILARITY_THRESHOLD and best_answer:
            print(f'[QA Cache] 命中，相似度={best_score:.4f}，intent={intent}')
            return best_answer

    except Exception as e:
        print(f'[QA Cache] 查询失败，降级: {e}')

    return None


async def _write_qa_cache(question: str, intent: str, answer: str) -> None:
    try:
        count = _redis_cache.scard(QA_CACHE_INDEX_KEY)
        if count >= QA_CACHE_MAX_ENTRIES:
            oldest_key = next(iter(_redis_cache.smembers(QA_CACHE_INDEX_KEY)))
            _redis_cache.srem(QA_CACHE_INDEX_KEY, oldest_key)
            _redis_cache.delete(f'{QA_CACHE_PREFIX}{oldest_key}')

        embedding = await encode_embedding(question)
        entry_id = f'{intent}:{hash(question)}'
        entry = {
            'question': question,
            'intent': intent,
            'answer': answer,
            'embedding': embedding,
            'created_at': time.time(),
        }
        _redis_cache.setex(
            f'{QA_CACHE_PREFIX}{entry_id}',
            QA_CACHE_TTL_SEC,
            json.dumps(entry, ensure_ascii=False),
        )
        _redis_cache.sadd(QA_CACHE_INDEX_KEY, entry_id)
        print(f'[QA Cache] 写入，intent={intent}，问题={question[:30]}...')
    except Exception as e:
        print(f'[QA Cache] 写入失败: {e}')


# ──────────────────────────────────────────────
# 三级意图识别：关键词 → 本地模型 → LLM API
# ──────────────────────────────────────────────

_INTENT_KEYWORDS: Dict[str, List[str]] = {
    'action-query': [
        '取消', '取消订单', '退款', '撤单',
        '修改地址', '改地址', '换地址', '更改收货地址',
        '拦截', '停止发货',
    ],
    'image-search-query': [
        '图片', '照片', '图', '看看图', '发图', '看图',
        '效果图', '展示图', '商品图', '实物图',
    ],
    'rule-query': [
        '退货', '换货', '退换', '退款政策', '售后',
        '保修', '质保', '维权', '投诉',
        '能退吗', '可以退吗', '怎么退', '怎么换',
        '几天内', '多少天', '期限',
    ],
    'info-query': [
        '价格', '多少钱', '参数', '规格', '型号',
        '库存', '有货吗', '有没有', '颜色', '尺寸', '重量',
        '材质', '功能', '配置', '支持', '兼容',
        '发货', '快递', '物流', '运费', '包邮',
        '什么时候', '几天到', '预计到达',
    ],
    'general-query': [
        '你好', '您好', '在吗', '帮我', '请问', '问一下',
        '谢谢', '感谢', '你是谁', 
    ],
}


def _keyword_match_intent(question: str) -> Optional[str]:
    q = question.lower()
    hit_counts: Dict[str, int] = {}
    hit_words: Dict[str, List[str]] = {}

    for intent, keywords in _INTENT_KEYWORDS.items():
        matched = [kw for kw in keywords if kw in q]
        # 去掉被其他匹配词包含的子串，避免"图片"同时命中"图"导致计数虚高
        matched = [kw for kw in matched if not any(kw != other and kw in other for other in matched)]
        if matched:
            hit_counts[intent] = len(matched)
            hit_words[intent] = matched

    if not hit_counts:
        return None

    if len(hit_counts) == 1:
        intent = next(iter(hit_counts))
        print(f'[Intent] 关键词唯一命中: {hit_words[intent]} → {intent}')
        return intent

    sorted_intents = sorted(hit_counts.items(), key=lambda x: x[1], reverse=True)
    best_intent, best_count = sorted_intents[0]
    second_intent, second_count = sorted_intents[1]

    print(f'[Intent] 多意图命中: { {k: v for k, v in sorted_intents} }')

    if best_count > second_count:
        print(f'[Intent] 关键词数量胜出: {hit_words[best_intent]} → {best_intent}')
        return best_intent

    print(f'[Intent] 关键词平局({best_intent} vs {second_intent}，各 {best_count} 个)，降级至本地模型')
    return None


# ──────────────────────────────────────────────
# 商品名匹配
# ──────────────────────────────────────────────

PRODUCT_NAME_CACHE_TTL_SEC = 300
_product_names_cache: List[str] = []
_product_names_cache_at = 0.0


def _normalize_text(text: str) -> str:
    lowered = (text or '').lower()
    return re.sub(r'[\s\-_:/\\|,.，。！？!?\(\)（）【】\[\]\"\'`]+', '', lowered)


def _load_product_names() -> List[str]:
    global _product_names_cache, _product_names_cache_at
    now = time.time()
    if _product_names_cache and (now - _product_names_cache_at) < PRODUCT_NAME_CACHE_TTL_SEC:
        return _product_names_cache

    names: List[str] = []
    try:
        records = graph.query(
            """
            MATCH (p:Product)
            WHERE p.name IS NOT NULL AND trim(p.name) <> ''
            RETURN DISTINCT p.name AS name
            """
        )
        names = [str(r['name']).strip() for r in records if r.get('name')]
    except Exception as e:
        print(f'加载商品词典失败(Neo4j): {e}')

    if not names:
        try:
            from data import product_names
            names = [str(name).strip() for name in product_names if str(name).strip()]
        except Exception as e:
            print(f'加载商品词典失败(data.product_names): {e}')

    dedup: List[str] = []
    seen = set()
    for name in names:
        key = _normalize_text(name)
        if not key or key in seen:
            continue
        seen.add(key)
        dedup.append(name)

    _product_names_cache = dedup
    _product_names_cache_at = now
    return _product_names_cache


def _try_match_product_name(question: str) -> Optional[str]:
    names = _load_product_names()
    if not names:
        return None

    question_lower = (question or '').lower()
    question_norm = _normalize_text(question)

    raw_hits = [name for name in names if name.lower() in question_lower]
    if raw_hits:
        return max(raw_hits, key=len)

    norm_hits = [name for name in names if _normalize_text(name) in question_norm]
    if norm_hits:
        return max(norm_hits, key=lambda x: len(_normalize_text(x)))

    best_name: Optional[str] = None
    best_score = 0.0
    for name in names:
        name_norm = _normalize_text(name)
        if not name_norm:
            continue
        score = SequenceMatcher(None, question_norm, name_norm).ratio()
        digits = ''.join(ch for ch in name_norm if ch.isdigit())
        if digits and digits in question_norm:
            score += 0.08
        if score > best_score:
            best_score = score
            best_name = name

    if best_name and best_score >= 0.58:
        return best_name

    return None


async def _extract_product_name_by_llm(question: str) -> str:
    extract_prompt = inject_prompt_template(EXTRACT_PROMPT, {'question': question})
    response = await llm.with_structured_output(ImageQueryOutput).ainvoke(extract_prompt)
    return (response.product_name or '').strip()


def parse_response(content: Union[str, List[Dict[str, Any]], Any]) -> str:
    if content in (None, '', []):
        return ''

    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and 'text' in item:
                return str(item['text']).strip()
            if isinstance(item, str) and item.strip():
                return item.strip()
        return ''

    return str(content).strip()


# ──────────────────────────────────────────────
# Graph 节点
# ──────────────────────────────────────────────

async def revise_question_node(state: State):
    print('处理 revise_question_node 节点')
    start = time.time()

    hist_messages, question = await parser_history_current_message(state['messages'])

    # safety_guard 和 改写/拆分 可并行，先做 guard（快）
    guard_result = await safety_guard(question)
    if guard_result.decision is True:
        return Command(
            goto='summary_node',
            update={'messages': [AIMessage(content=guard_result.reason)]},
        )

    dic = {'hist_messages': hist_messages or '无', 'question': question}
    revise_prompt = inject_prompt_template(REWRITE_DECOMPOSE_PROMPT, dic)
    response = await llm.with_structured_output(RewriteDecomposeOutput).ainvoke(revise_prompt)

    revised_question = response.revised_question.strip() or question
    sub_questions = response.sub_questions or [revised_question]

    print('改写后的问题:', revised_question)
    print('拆分后的子问题:', sub_questions)
    print(f'revise_question_node 耗时: {time.time() - start:.2f}s')

    return Command(
        goto='decompose_node',
        update={
            'messages': [AIMessage(content=revised_question)],
            'sub_questions': sub_questions,
            'sub_answers': ['__RESET__'],
        },
    )


async def decompose_node(state: State):
    print('处理 decompose_node 节点')
    start = time.time()

    existing = state.get('sub_questions')
    if existing:
        print('复用 revise 结果，跳过额外拆分')
        return {}

    _, question = await parser_history_current_message(state['messages'])
    decompose_prompt = inject_prompt_template(PLANNER_SYSTEM_PROMPT, {'question': question})
    decompose_questions = await llm.with_structured_output(Decompose).ainvoke(decompose_prompt)

    print(f'decompose_node 耗时: {time.time() - start:.2f}s')
    return {'sub_questions': decompose_questions.questions}


async def map_node(state: State):
    sub_questions = state.get('sub_questions') or []
    print(f'并发处理 {len(sub_questions)} 个子问题: {sub_questions}')

    if not sub_questions:
        return {'sub_answers': []}

    async def _process_single(q: str):
        return await process_single_question_node(
            {
                'current_sub_question': q,
                'messages': state['messages'],
            }
        )

    results = await asyncio.gather(*[_process_single(q) for q in sub_questions])
    merged_answers: List[SubAnswer] = []
    for result in results:
        merged_answers.extend(result.get('sub_answers', []))

    return {'sub_answers': merged_answers}


async def process_single_question_node(state: SubQuestionState):
    question = state['current_sub_question']
    hist_messages, _ = await parser_history_current_message(state['messages'])

    start = time.time()

    # 第一级：关键词匹配
    intent_type = _keyword_match_intent(question)
    if intent_type:
        print(f'[Intent] 关键词匹配，耗时: {time.time() - start:.4f}s')
    else:
        # 第二级：本地分类模型
        response = predict(question)
        if response['confidence'] > 0.9:
            intent_type = response['label']
            print(f'[Intent] 本地模型，置信度={response["confidence"]:.3f}，耗时: {time.time() - start:.2f}s')
        else:
            # 第三级：LLM API
            print(f'[Intent] 本地模型置信度不足({response["confidence"]:.3f})，升级至 LLM...')
            prompt = inject_prompt_template(ROUTER_SYSTEM_PROMPT, {'question': question})
            router_result = await llm.with_structured_output(Router).ainvoke(prompt)
            intent_type = router_result.type
            print(f'[Intent] LLM 路由，耗时: {time.time() - start:.2f}s')

    # action-query 不走缓存
    if intent_type != 'action-query':
        cached = await _lookup_qa_cache(question, intent_type)
        if cached is not None:
            print('[QA Cache] 直接返回缓存结果')
            answer_type = 'image' if intent_type == 'image-search-query' else 'text'
            return {'sub_answers': [{'type': answer_type, 'content': cached}]}

    answer = ''
    answer_type = 'text'

    if intent_type == 'general-query':
        answer = await general_query_node(question)
    elif intent_type == 'action-query':
        answer = await action_query_node(question, hist_messages)
    elif intent_type == 'info-query':
        answer = await info_query_node(question)
    elif intent_type == 'rule-query':
        answer = await rule_query_node(question, hist_messages)
    elif intent_type == 'image-search-query':
        answer = await image_query_node(question, hist_messages)
        answer_type = 'image'
    else:
        answer = f'抱歉，暂时无法识别该意图: {intent_type}。'

    if intent_type != 'action-query' and answer:
        await _write_qa_cache(question, intent_type, answer)

    return {'sub_answers': [{'type': answer_type, 'content': answer}]}


async def summary_node(state: State):
    print('处理 summary_node 节点')
    start = time.time()

    sub_questions = state['sub_questions']
    sub_answers = state['sub_answers']

    text_answers: List[str] = []
    image_blocks: List[str] = []
    for item in sub_answers:
        if isinstance(item, dict):
            if item.get('type') == 'image':
                image_blocks.append(item.get('content', ''))
            else:
                text_answers.append(item.get('content', ''))
        elif isinstance(item, str) and item != '__RESET__':
            text_answers.append(item)

    if text_answers:
        dic = {'questions': sub_questions, 'answer': text_answers}
        summary_prompt = inject_prompt_template(SUMMARIZE_SYSTEM_PROMPT, dic)
        response = await llm.ainvoke(summary_prompt)
        summary_text = parse_response(response.content)
    elif image_blocks:
        summary_text = '以下是为您找到的图片：\n'
    else:
        summary_text = '抱歉，没有找到相关回答。'

    sections: List[str] = []
    if summary_text:
        sections.append(summary_text)
    if image_blocks:
        sections.append('\n'.join(image_blocks))

    content = '\n\n'.join(sections)
    print(f'summary_node 耗时: {time.time() - start:.2f}s')
    return {'messages': [AIMessage(content)]}


async def general_query_node(question: str):
    print('处理 general_query_node 节点')
    start = time.time()
    prompt = inject_prompt_template(GENERAL_QUERY_SYSTEM_PROMPT, {'question': question})
    response = await llm.ainvoke(prompt)
    print(f'general_query_node 耗时: {time.time() - start:.2f}s')
    return parse_response(response.content)


async def llm_generate_cypher(question, cypher_prompt_template):
    dic = {'schema': schema, 'question': question}
    cypher_prompt = inject_prompt_template(cypher_prompt_template, dic)
    cypher_generation = await llm.ainvoke(cypher_prompt)
    cypher_generation = parse_response(cypher_generation.content)

    print(f'生成的 Cypher: {cypher_generation}')

    ok, errors = full_cypher_validation(cypher_generation, schema)
    if ok:
        return True, cypher_generation

    print(f'Cypher 校验失败: {errors}，正在重试...')
    retry_prompt = inject_prompt_template(
        CYPHER_PROMPT_FROM_ERROR,
        {
            'error_msg': errors,
            'cypher_generation': cypher_generation,
            'schema': schema,
            'question': question,
        },
    )
    retry_result = await llm.ainvoke(retry_prompt)
    retry_cypher = parse_response(retry_result.content)

    ok, errors = full_cypher_validation(retry_cypher, schema)
    if ok:
        return True, retry_cypher

    return False, f'仍然存在 Cypher 错误: {errors}'


async def info_query_node(question: str):
    print('处理 info_query_node 节点')
    start = time.time()
    ok, cypher_generation = await llm_generate_cypher(question, CYPHER_PROMPT1)
    print(f'info_query_node 耗时: {time.time() - start:.2f}s')
    if ok:
        return await run_graph_query(cypher_generation)
    return cypher_generation


async def rule_query_node(question: str, hist_messages: Optional[List[dict]]):
    del hist_messages

    print('处理 rule_query_node 节点')
    start = time.time()

    # 并行：商品名词典匹配 + embedding 编码（互不依赖）
    match_task = asyncio.to_thread(_try_match_product_name, question)
    embed_task = encode_embedding(question)
    product_name, query_vector = await asyncio.gather(match_task, embed_task)

    if product_name:
        print(f'商品名词典命中: {product_name}')
    else:
        product_name = await _extract_product_name_by_llm(question)
        if product_name:
            print(f'商品名由 LLM 提取: {product_name}')
        else:
            return '抱歉，无法识别您要咨询的商品名称。'

    cypher = """
        MATCH (p:Product{name:$product_name})-[:拥有]->(policy:Policy)
        WITH collect(policy) AS targetPolicies

        CALL db.index.vector.queryNodes('policy_embeddings', $topk, $query_vector)
        YIELD node, score
        WHERE node IN targetPolicies

        RETURN node.text AS text, score
        ORDER BY score DESC
    """

    records = await run_graph_query(
        cypher,
        params={'product_name': product_name, 'topk': 6, 'query_vector': query_vector},
    )

    if not records:
        llm_product_name = await _extract_product_name_by_llm(question)
        if llm_product_name and llm_product_name != product_name:
            print(f'词典未命中有效数据，回退 LLM 商品名: {llm_product_name}')
            product_name = llm_product_name
            records = await run_graph_query(
                cypher,
                params={'product_name': product_name, 'topk': 6, 'query_vector': query_vector},
            )

    if not records:
        return f'抱歉，未找到 {product_name} 的相关规则信息。'

    chunks = [record['text'] for record in records]
    prompt = inject_prompt_template(LLM_GENERATE_PROMPT, {'context_list': chunks, 'question': question})
    response = await llm.ainvoke(prompt)

    print(f'rule_query_node 耗时: {time.time() - start:.2f}s')
    return parse_response(response.content)


async def action_query_node(question: str, hist_messages: Optional[List[dict]]):
    print('处理 action_query_node 节点')
    start = time.time()

    prompt = inject_prompt_template(ACTION_SYSTEM_PROMPT, {'hist_messages': hist_messages, 'question': question})
    response = await llm.with_structured_output(ActionOutput).ainvoke(prompt)

    if response.decision == 'end':
        return response.reason

    order_id = response.order_id
    customer_id = response.customer_id

    if response.decision == 'cancel_order':
        cypher = """
            MATCH (c:Customer {id:$customer_id})-[:下单]->(o:Order {id:$order_id})
            SET o.payment_status='已退款'
            WITH o
            OPTIONAL MATCH (o)-[:派送]->(s:Shipment)
            SET s.current_status='拦截中'
            RETURN o.id AS id, COALESCE(s.current_status, '无派送单') AS new_status
        """
        result = await run_graph_query(cypher, params={'customer_id': customer_id, 'order_id': order_id})
        if result:
            new_message = f"订单 {order_id} 的状态已更新为：{result[0]['new_status']}。"
        else:
            new_message = f'操作失败：未找到订单 {order_id}，或该订单不属于当前用户。'
        print(f'action_query_node 耗时: {time.time() - start:.2f}s')
        return new_message

    if response.decision == 'revise_address':
        new_address = response.new_address
        if not new_address:
            return '请提供新的收货地址后，我再帮您修改。'
        cypher = """
            MATCH (c:Customer {id:$customer_id})-[:下单]->(o:Order {id:$order_id})
            MATCH (o:Order {id:$order_id})-[:关联]->(a:Address)
            SET a.detail_address=$new_address
            RETURN a.address_id AS address_id, '地址修改成功' AS status
        """
        result = await run_graph_query(
            cypher,
            params={'customer_id': customer_id, 'order_id': order_id, 'new_address': new_address},
        )
        if result:
            new_message = f'订单 {order_id} 的地址已更新为：{new_address}。'
        else:
            new_message = f'操作失败：未找到订单 {order_id}，或该订单不属于当前用户。'
        print(f'action_query_node 耗时: {time.time() - start:.2f}s')
        return new_message

    return '抱歉，当前操作未能执行。'


async def image_query_node(question: str, hist_messages: Optional[List[dict]]) -> str:
    del hist_messages

    print('处理 image_query_node 节点')

    product_name = _try_match_product_name(question)
    if product_name:
        print(f'商品名词典命中: {product_name}')
    else:
        product_name = await _extract_product_name_by_llm(question)
        if product_name:
            print(f'商品名由 LLM 提取: {product_name}')

    if not product_name:
        return '抱歉，无法识别您要查询的商品名称。'

    cypher = """
        MATCH (p:Product {name: $product_name})-[:拥有]->(img:Image)
        RETURN img.url AS url, img.caption AS caption
        LIMIT 2
    """

    try:
        results = await run_graph_query(cypher, params={'product_name': product_name})
        if not results:
            llm_product_name = await _extract_product_name_by_llm(question)
            if llm_product_name and llm_product_name != product_name:
                print(f'词典未命中有效图片，回退 LLM 商品名: {llm_product_name}')
                product_name = llm_product_name
                results = await run_graph_query(cypher, params={'product_name': product_name})

        if not results:
            return f'抱歉，未找到 {product_name} 的图片。'

        blocks = []
        for record in results:
            url = record.get('url', '')
            caption = record.get('caption', '商品图片')
            blocks.append(f'![{caption}]({url})\n<sub>{caption}</sub>')

        return '\n\n'.join(blocks)
    except Exception as e:
        print(f'图片查询出错: {e}')
        return f'查询图片时出现错误：{str(e)}'


async def safety_guard(question):
    full_system_message = inject_prompt_template(INPUT_GUARDRAILS_SYSTEM_PROMPT, {'schema': schema, 'question': question})
    return await llm.with_structured_output(GuardOutput).ainvoke(full_system_message)
