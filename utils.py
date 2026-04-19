import os
import re
import openai
from openai import OpenAI, OpenAIError
from dotenv import load_dotenv
from typing import Literal, TypedDict, Annotated, Optional, Union, List, Dict, Any, Set
import time
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_neo4j import Neo4jGraph
import glob
import base64
import mimetypes

load_dotenv()

graph = Neo4jGraph(
    url=os.getenv("neo4j_url"),  # 从 Aura 控制台复制
    username=os.getenv("neo4j_user"),
    password=os.getenv("neo4j_password"),
    database=os.getenv("neo4j_database")  # Aura 的默认数据库名就是 neo4j
)


def create_openai_llm(
        model: str = os.getenv('OPENAI_LLM_MODEL'),
        base_url: Optional[str] = os.getenv('BASE_URL'),
        api_key: Optional[str] = os.getenv('API_KEY'),
        **kwargs,
):
    """
    Create a ChatOpenAI instance with the specified configuration
    """
    # Only include base_url in the arguments if it's not None or empty
    llm_kwargs = {"model": model, **kwargs}

    if base_url:  # This will handle None or empty string
        llm_kwargs["base_url"] = base_url

    if api_key:  # This will handle None or empty string
        llm_kwargs["api_key"] = api_key

    return ChatOpenAI(**llm_kwargs)


def create_gem_llm(
        model: str = os.getenv('GEMINI_LLM_MODEL'),
        base_url: Optional[str] = os.getenv('GEMINI_BASE_URL'),
        api_key: Optional[str] = os.getenv('API_KEY'),
        **kwargs,
):
    """
    Create a ChatOpenAI instance with the specified configuration
    """
    # Only include base_url in the arguments if it's not None or empty
    llm_kwargs = {"model": model, **kwargs}

    if base_url:  # This will handle None or empty string
        llm_kwargs["base_url"] = base_url

    if api_key:  # This will handle None or empty string
        llm_kwargs["api_key"] = api_key

    return ChatGoogleGenerativeAI(**llm_kwargs)


def get_graph_schema() -> Dict:
    """通过 Neo4j 原生查询获取结构化 Schema（修复标签格式）"""
    # 获取节点标签及属性
    node_query = """
    CALL db.schema.nodeTypeProperties()
    YIELD nodeType, propertyName, mandatory
    RETURN nodeType, collect(propertyName) as properties
    """
    nodes = graph.query(node_query)

    # 获取关系类型及属性
    rel_query = """
    CALL db.schema.relTypeProperties()
    YIELD relType, propertyName, mandatory
    RETURN relType, collect(propertyName) as properties
    """
    rels = graph.query(rel_query)

    # 清理标签/关系类型格式（移除冒号、反引号）
    def clean_label(label: str) -> str:
        return label.strip().lstrip(':').strip('`')

    # 结构化结果（修复格式）
    node_properties = {clean_label(item["nodeType"]): item["properties"] for item in nodes}
    rel_properties = {clean_label(item["relType"]): item["properties"] for item in rels}

    return {
        "node_labels": set(node_properties.keys()),
        "node_properties": node_properties,
        "rel_types": set(rel_properties.keys()),
        "rel_properties": rel_properties
    }

from typing import Tuple
def validate_cypher_syntax(cypher: str) -> Tuple[bool, str]:
    """
    修复：验证 Cypher 语法合法性（返回是否合法+错误信息，处理空输入）
    """
    # 第一步：处理空输入/非字符串
    if not isinstance(cypher, str) or not cypher.strip():
        return False, "Cypher语句不能为空且必须是字符串类型"

    # 第二步：清理注释和多余换行（修复正则，处理多行注释）
    try:
        # 移除单行注释 // ...
        clean_cypher = re.sub(r"//.*?$", "", cypher, flags=re.MULTILINE)
        # 移除多行注释 /* ... */
        clean_cypher = re.sub(r"/\*.*?\*/", "", clean_cypher, flags=re.DOTALL)
        # 移除多余空白/换行
        clean_cypher = re.sub(r"\s+", " ", clean_cypher).strip()

        # 第三步：空值二次校验
        if not clean_cypher:
            return False, "Cypher语句清理后为空"

        # 第四步：用 EXPLAIN 验证语法（不执行查询）
        graph.query(f"EXPLAIN {clean_cypher}")
        return True, ""
    except Exception as e:
        error_msg = f"语法验证失败：{str(e)}"
        return False, error_msg


def extract_cypher_elements(cypher: str) -> Dict[str, Set]:
    """精准提取 Cypher 中的节点标签、关系类型、属性"""
    elements = {
        "node_labels": set(),
        "rel_types": set(),
        "node_props": set(),
        "rel_props": set()
    }

    # 提取节点标签（匹配 :Label 或 (n:Label) 格式）
    label_matches = re.findall(r"\([^)]*:\s*(\w+)", cypher)
    elements["node_labels"].update([label for label in label_matches if label])

    # 提取关系类型（匹配 -[:REL_TYPE]-> 格式）
    rel_matches = re.findall(r"-\[:\s*(\w+)", cypher)
    elements["rel_types"].update([rel for rel in rel_matches if rel])

    # 提取节点属性（匹配 alias.prop 格式，排除函数调用）
    node_prop_matches = re.findall(r"\b([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\b(?!\s*\()", cypher)
    elements["node_props"].update([prop for _, prop in node_prop_matches])

    # 提取关系属性（匹配 [r:REL {prop: ...}] 格式）
    rel_prop_matches = re.findall(r"\[.*?:.*?\{([^}]+)", cypher)
    for match in rel_prop_matches:
        props = re.findall(r"([a-zA-Z0-9_]+)\s*:", match)
        elements["rel_props"].update(props)

    return elements


def validate_cypher_schema(cypher: str, graph_schema: Optional[Dict] = None) -> Tuple[bool, List[str]]:
    """验证 Cypher 元素是否匹配真实 Schema"""
    GRAPH_SCHEMA = graph_schema if graph_schema is not None else get_graph_schema()
    elements = extract_cypher_elements(cypher)
    # print('cypher---->', cypher)
    # print('GRAPH_SCHEMA---->', GRAPH_SCHEMA)
    # print('elements---->', elements)
    errors = []
    # Neo4j向量索引相关保留词，这些不是节点/关系属性，直接排除
    SYSTEM_KEYWORDS = {"index", "vector", "queryNodes", "db", "topk", "query_vector"}

    # 检查节点标签
    invalid_labels = elements["node_labels"] - GRAPH_SCHEMA["node_labels"]
    if invalid_labels:
        errors.append(f"无效节点标签：{invalid_labels}")

    # 检查关系类型
    invalid_rels = elements["rel_types"] - GRAPH_SCHEMA["rel_types"]
    if invalid_rels:
        errors.append(f"无效关系类型：{invalid_rels}")

    # 检查节点属性（需关联标签，这里简化为检查属性是否存在于任意标签）
    all_node_props = set()
    for props in GRAPH_SCHEMA["node_properties"].values():
        all_node_props.update(props)
    invalid_node_props = (elements["node_props"] - all_node_props) - SYSTEM_KEYWORDS
    if invalid_node_props:
        errors.append(f"无效节点属性：{invalid_node_props}")

    # 检查关系属性
    all_rel_props = set()
    for props in GRAPH_SCHEMA["rel_properties"].values():
        all_rel_props.update(props)
    invalid_rel_props = elements["rel_props"] - all_rel_props
    if invalid_rel_props:
        errors.append(f"无效关系属性：{invalid_rel_props}")

    return len(errors) == 0, errors


def validate_cypher_safety(cypher: str) -> (bool, List[str]):
    """
    校验 Cypher 的安全性，返回 (是否安全, 错误信息列表)
    """
    errors = []
    cypher_upper = cypher.strip().upper()

    # ========== 1. 禁止破坏性操作 ==========
    dangerous_commands = {
        # 数据修改
        "CREATE ": "禁止创建操作（CREATE）",
        "MERGE ": "禁止合并操作（MERGE）",
        "SET ": "禁止属性修改（SET）",
        "DELETE ": "禁止删除操作（DELETE）",
        "REMOVE ": "禁止移除属性（REMOVE）",
        # 结构修改
        "DROP ": "禁止删除结构（DROP）",
        "ALTER ": "禁止修改结构（ALTER）",
        "CREATE CONSTRAINT ": "禁止创建约束（CREATE CONSTRAINT）",
        "CREATE INDEX ": "禁止创建索引（CREATE INDEX）",
        # 管理操作
        # "CALL DBMS. ": "禁止数据库管理操作（CALL DBMS.）",
        # "CALL SCHEMA. ": "禁止Schema操作（CALL SCHEMA.）",
        # "CALL DB. ": "禁止数据库操作（CALL DB.）"
    }

    for cmd, msg in dangerous_commands.items():
        if cmd in cypher_upper:
            errors.append(msg)

    return len(errors) == 0, errors


def full_cypher_validation(cypher: str, graph_schema: Optional[Dict] = None) -> Tuple[bool, List[str]]:
    """完整的 Cypher 验证流程：语法 → Schema → 安全"""
    errors = []

    # 1. 语法验证
    is_validate, validate_errors = validate_cypher_syntax(cypher)
    if not is_validate:
        errors.append(validate_errors)
        return len(errors) == 0, errors
    # 2. Schema 验证
    is_schema, schema_errors = validate_cypher_schema(cypher, graph_schema)
    if not is_schema:
        errors.extend(schema_errors)
        return len(errors) == 0, errors
    # 3. 安全验证
    is_safe, safety_errors = validate_cypher_safety(cypher)
    if not is_safe:
        errors.extend(safety_errors)
        return len(errors) == 0, errors
    return len(errors) == 0, errors


def parse_content(content: Union[str, List[Dict], Any]) -> str:
    if content is None or content == "" or content == []:
        return ""
    # 如果是列表（Gemini 格式），提取 text 字段
    if isinstance(content, list) and len(content) > 0:
        for item in content:
            if isinstance(item, dict) and 'text' in item:
                return item['text'].strip()
    else:  # 如果是字符串（GPT 格式），直接返回
        return content.strip()


def encode_image_to_base64(image_path):
    """读取图片文件并转换为 Base64 字符串"""
    # 自动获取图片的 MIME 类型 (例如 image/jpeg, image/png)
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/jpeg"  # 默认

    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')

    # 返回符合 Data URI scheme 的格式：data:<mime_type>;base64,<data>
    return f"data:{mime_type};base64,{encoded_string}"


def get_files(base_dir, valid_extensions=None):
    """
    遍历指定目录，获取所有产品的详情图路径。

    Args:
        base_dir (str): 爬虫保存图片的基础目录。
        valid_extensions (list): 需要提取的图片后缀列表。默认提取 jpg, jpeg, png, webp。

    Returns:
        dict: 格式为 {"产品名称": ["图片路径1", "图片路径2", ...]}
    """
    if valid_extensions is None:
        valid_extensions = ['.jpg', '.jpeg', '.png', '.webp']

    product_image_map = {}

    # 匹配 base_dir 下的所有一级子目录（即产品目录）
    product_dirs = glob.glob(os.path.join(base_dir, "*"))

    for product_path in product_dirs:
        # 确保它是一个文件夹，而不是单独的文件
        if not os.path.isdir(product_path):
            continue

        product_name = os.path.basename(product_path)
        img_dir = os.path.join(product_path, "detail_image")

        # 如果这个产品没有 detail_image 文件夹，直接跳过
        if not os.path.exists(img_dir):
            continue

        image_files = []
        for ext in valid_extensions:
            # 匹配小写后缀 (如 *.jpg)
            image_files.extend(glob.glob(os.path.join(img_dir, f"*{ext}")))
            # 匹配大写后缀 (如 *.JPG)，防止在 Linux/Mac 系统下因大小写敏感漏抓图片
            image_files.extend(glob.glob(os.path.join(img_dir, f"*{ext.upper()}")))

        # 去重（防止扩展名大小写一样时重复添加）并按文件名排序
        image_files = sorted(list(set(image_files)))

        # 只有当该产品下确实有符合条件的图片时，才加入到字典中
        if image_files:
            product_image_map[product_name] = image_files

    return product_image_map


if __name__ == "__main__":
    print(get_graph_schema())
