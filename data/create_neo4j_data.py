# Customer: customer_id , properties: {name, phone_number, membership_level}   - 谁
# Order: order_id, properties:{total_amount, payment_status, create_time} - 买了  # 这里可以加一个更新时间，用于退货这类的
# Product: product_id, properties:{ name, category}
# SKU: SKU_id, properties: {color, weight, storage（内存）, price, stock_status} - 什么
# Shipment（物流）: shipment_id, {tracking_number（单号）, carrier, current_location, current_status, estimated_delivery（预计送达时间）}
# Address： address_id, {receiver_name, receiver_phone, detail_address, is_default)
# Policy：{text，vector}
# Image：{caption， url}


# 关系：
# Customer -> 下单{device} -> Order，
# Order -> 包含{quantity,actual_paid_price} -> SKU，
# Order -> 派送 -> Shipment
# SKU -> 属于 -> Product
# Customer -> 绑定 -> Address
# Order -> 关联{address_type=['receive', 'return']-收货还是退货} -> Address
# product -> 拥有 -> policy

# 这里似乎用不上社区报告，graphrag通常会把图谱中紧密联系的节点抱团变成一个社区，然后让大模型写一段总结摘要。通常适用于跨文档，开放性问题

import os
import json
import random
import sys
from faker import Faker
from datetime import timedelta
from langchain_neo4j import Neo4jGraph
from dotenv import load_dotenv
from collections import defaultdict
from sentence_transformers import SentenceTransformer
import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 将根目录加入 Python 模块搜索路径
sys.path.append(PROJECT_ROOT)
from data import product_names

load_dotenv()


DEFAULT_IMAGE_ROOT = os.path.join(PROJECT_ROOT, 'taobao_search_images')
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "image")
TAOBAO_IMAGE_ROOT = os.getenv("TAOBAO_IMAGE_ROOT", DEFAULT_IMAGE_ROOT)
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}


def safe_product_slug(name: str) -> str:
    """将商品名称转换成用于文件夹的安全名称"""
    return (
        name.replace(' ', '_')
        .replace('/', '_')
        .replace('\\', '_')
        .replace(':', '_')
    )


def collect_product_images(base_dir: str, valid_extensions=None):
    """扫描本地目录，构建 {safe_name: [object_name,...]} 映射"""
    if valid_extensions is None:
        valid_extensions = IMAGE_EXTENSIONS
    mapping = {}
    if not os.path.isdir(base_dir):
        return mapping

    for entry in os.listdir(base_dir):
        product_dir = os.path.join(base_dir, entry)
        if not os.path.isdir(product_dir):
            continue
        detail_dir = os.path.join(product_dir, 'detail_image')
        if not os.path.isdir(detail_dir):
            continue

        rel_paths = []
        for root, _, files in os.walk(detail_dir):
            for filename in files:
                if os.path.splitext(filename)[1].lower() not in valid_extensions:
                    continue
                abs_path = os.path.join(root, filename)
                rel_path = os.path.relpath(abs_path, base_dir).replace('\\', '/')
                rel_paths.append(rel_path)

        if rel_paths:
            mapping[safe_product_slug(entry)] = sorted(rel_paths)

    return mapping


def build_minio_url(object_name: str, bucket_name: str = None, endpoint: str = None) -> str:
    bucket = bucket_name or MINIO_BUCKET
    host = endpoint or MINIO_ENDPOINT
    normalized = object_name.replace('\\', '/')
    normalized = normalized.split('/')[-1]
    return f"http://{host}/{bucket}/{normalized}"


membership_level = ['非会员', 'vip', 'svip']
payment_status = ['未支付', '已支付', '已退款']
stock_status = ['在库', '低库存', '缺货', '待补货', '停产']
carrier = ['中国邮政', '顺丰', '京东物流', '中通', '圆通', '申通', '极兔']
paid_status = ['待发货', '已揽收', '运输中', '派送中', '已签收', '签收失败 / 无法派送']
unpaid_status = ['退回中', '已退回']
color = ['red', 'white', 'black', 'blue', 'gray']
categories = ['智能手机', '笔记本电脑', '耳机', '电视机', '鼠标', '键盘', '显卡', '手表']
category_distribution = [50, 20, 20, 10, 5, 5, 5, 5]
storages = ['1TB', '128GB', '256GB', '512GB']

device = ['android', 'ios', 'pc']

address_type = ['receive', 'return']

fake = Faker('zh_CN')

model = SentenceTransformer(
    "./Qwen3-Embedding-0.6B",
    model_kwargs={"torch_dtype": torch.bfloat16},
    device="cpu"   # gpu的torch还要重新下载
)
model.eval()

def generate_graph(num_customers=1000):
    # 先生成商品库和规格，一个商品有多个规格
    image_map = collect_product_images(TAOBAO_IMAGE_ROOT, IMAGE_EXTENSIONS)
    nodes = []
    edges = []
    product_idx = 0
    sku_pool = []   # 用于给订单生成商品数据
    sku_price = {}    # 用于打折
    for cat, count in zip(categories, category_distribution):
        for _ in range(count):
            p_name = product_names[product_idx]
            product_id = f"product_{product_idx:04d}"
            safe_p_name = safe_product_slug(p_name)
            absolute_image_path = os.path.join(TAOBAO_IMAGE_ROOT, safe_p_name, f"{safe_p_name}.md")
            # 先处理product的policy和image节点：
            if os.path.exists(absolute_image_path):

                with open(absolute_image_path, 'r', encoding='utf-8') as f:
                    md = f.read()
                paragraphs = [p.strip() for p in md.split('\n\n') if p.strip()][1:]

                embeddings = model.encode(paragraphs, normalize_embeddings=True)
                for p_idx, (embedding, para) in enumerate(zip(embeddings, paragraphs)):
                    policy_id = f"policy_{product_idx:04d}_{p_idx:04d}"
                    nodes.append({
                        'label': 'Policy',
                        'id': policy_id,
                        'properties': {
                            'embedding': embedding.tolist(),
                            'text': para
                        }
                    })

                    edges.append({
                        'source': product_id,
                        'target': policy_id,
                        'relation': '拥有',
                        'properties': {}
                    })

            nodes.append({
                'label': 'Product',
                'id': product_id,
                'properties': {'name': p_name, 'category': cat}
            })

            image_rel_paths = image_map.get(safe_p_name, [])
            for img_idx, object_name in enumerate(image_rel_paths):
                image_id = f"image_{product_id}_{img_idx:04d}"
                nodes.append({
                    'label': 'Image',
                    'id': image_id,
                    'properties': {
                        'url': build_minio_url(object_name),
                        'caption': f"{p_name} 图片{img_idx + 1}",
                    }
                })
                edges.append({
                    'source': product_id,
                    'target': image_id,
                    'relation': '拥有',
                    'properties': {}
                })

            nums_sku = random.randint(1, 6)
            for s_idx in range(nums_sku):
                sku_id = f'sku_{product_id}_{s_idx}'
                price = round(random.uniform(99, 9999), 2)

                nodes.append({
                    'label': 'SKU',
                    'id': sku_id,
                    'properties': {
                        'color': random.choice(color),
                        'weight': f'{round(random.uniform(0.1, 5), 2)}kg',
                        'storage': random.choice(storages) if cat in ['智能手机', '笔记本电脑', '电视机'] else '无',
                        'price': price,
                        'stock_status': random.choice(stock_status)
                    }
                })
                sku_pool.append(sku_id)
                sku_price[sku_id] = price

                # 建立实体间的关系
                edges.append({
                    'source': sku_id,
                    'target': product_id,
                    'relation': '属于',
                    'properties': {}
                })
            product_idx += 1

    # 生成客户，订单，物流数据，一个客户对应多个订单和物流，一个客户有多个地址，每个订单有一个地址
    for c_idx in range(num_customers):
        customer_id = f'customer_{c_idx:04d}'
        name = fake.name()
        phone = fake.phone_number()
        nodes.append({
            'label': 'Customer',
            'id': customer_id,
            'properties': {
                'name': name,
                'phone': phone,  #
                'level': random.choice(membership_level)
            }
        })
        # 生成多个地址，第一个地址是默认地址
        address_list = []  # 和订单关联
        num_address = random.randint(1, 6)
        for address_idx in range(num_address):
            address_id = f'address_{fake.random_number(8)+address_idx}'
            address_list.append(address_id)
            nodes.append({
                'label': 'Address',
                'id': address_id,
                'properties': {
                    'name': name,
                    'phone': phone if address_idx == 0 else fake.phone_number(),
                    'detail_address': fake.address().replace('\n', ''),
                    'is_default': True if address_idx == 0 else False
                }
            })
            # 建立客户和地址的关系
            edges.append({
                'source': customer_id,
                'target': address_id,
                'relation': '绑定',
                'properties': {}
            })

        num_orders = random.randint(1, 4)  # 下单多个包裹
        for order_idx in range(num_orders):
            order_id = f'order_{fake.random_number(8)+order_idx}'
            create_time = fake.date_time_between(start_date='-1y', end_date='now')
            create_time_str = create_time.strftime("%Y-%m-%d %H:%M:%S")
            p_status = random.choice(payment_status)

            # 购买的sku和数量，价格
            buy_items = []
            total_amount = 0
            num_items = random.randint(1, 3)  # 买几件商品
            select_sku = random.sample(sku_pool, num_items)

            for sku_id in select_sku:
                qty = random.randint(1, 2)  # 每种商品买了几件
                price = sku_price[sku_id] * random.uniform(0.7, 1)
                actual_price = price * qty
                total_amount += actual_price
                buy_items.append({
                    'sku_id': sku_id,
                    'order_id': order_id,
                    'quantity': qty,
                    'actual_price': actual_price
                })

            # 创建order节点
            nodes.append({
                'label': 'Order',
                'id': order_id,
                'properties': {
                    'total_amount': total_amount,
                    'payment_status': p_status,
                    'create_time': create_time_str
                }
            })

            # 建立客户和订单的关系
            edges.append({
                'source': customer_id,
                'target': order_id,
                'relation': '下单',
                'properties': {'device': random.choice(device)}
            })

            # 建立订单和商品的关系
            for item in buy_items:
                edges.append({
                    'source': item['order_id'],
                    'target': item['sku_id'],
                    'relation': '包含',
                    'properties': {
                        'quantity': item['quantity'],
                        'actual_price': item['actual_price']
                    }
                })

            # 建立订单和地址的关系
            edges.append({
                'source': order_id,
                'target': random.choice(address_list),
                'relation': '关联',
                'properties': {
                    'address_type': random.choice(address_type)
                }
            })
            # 建立物流节点及关系
            if p_status in ['已支付', '已退款']:
                shipment_id = f'ship_{fake.random_number(10)}'
                est_delivery = create_time + timedelta(days=random.randint(2, 5))

                nodes.append({
                    "label": "Shipment",
                    "id": shipment_id,
                    "properties": {
                        "tracking_number": fake.bothify(text='??#########'),  # 随机生成如 JD123456789
                        "carrier": random.choice(carrier),
                        "current_status": random.choice(paid_status) if p_status == '已支付' else random.choice(unpaid_status),
                        "estimated_delivery": est_delivery.strftime("%Y-%m-%d %H:%M:%S")
                    }
                })

                edges.append({
                    'source': order_id,
                    'target': shipment_id,
                    'relation': '派送',
                    'properties': {}
                })

    return {"nodes": nodes, "edges": edges}

graph = Neo4jGraph(
    url=os.getenv("neo4j_url"),  # 从 Aura 控制台复制
    username=os.getenv("neo4j_user"),
    password=os.getenv("neo4j_password"),
    database=os.getenv("neo4j_database")  # Aura 的默认数据库名就是 neo4j
)


def import_to_neo4j(graph_data, clear=True, batch_size=2000):
    # ------------------- 1. 连接数据库 -------------------
    try:
        graph = Neo4jGraph(
            url=os.getenv("neo4j_url"),
            username=os.getenv("neo4j_user"),
            password=os.getenv("neo4j_password"),
            database=os.getenv("neo4j_database")
        )
        print("✅ 成功连接 Neo4j 数据库")
    except Exception as e:
        print(f"❌ 连接 Neo4j 失败：{e}")
        return

    # ------------------- 2. 唯一约束 -------------------
    labels = ["Customer", "Order", "SKU", "Product", "Shipment", "Address", "Policy", "Image"]
    for label in labels:
        cypher = f"""
        CREATE CONSTRAINT IF NOT EXISTS
        FOR (n:{label}) REQUIRE n.id IS UNIQUE
        """
        graph.query(cypher)
    print("✅ 已创建唯一约束 (id)")

    # ------------------- 3. 创建向量索引 (针对 Policy 节点) -------------------
    # 注意：这里的 dimensions 需与 Qwen3-0.6B 匹配（通常是 1024）
    vector_index_cypher = """
        CREATE VECTOR INDEX policy_embeddings IF NOT EXISTS
        FOR (n:Policy) ON (n.embedding)
        OPTIONS {indexConfig: {
          `vector.dimensions`: 1024,
          `vector.similarity_function`: 'cosine'
        }}
        """
    graph.query(vector_index_cypher)
    print("✅ 已创建向量索引 (policy_embeddings)")

    # ------------------- 4. 清空数据库 -------------------
    if clear:
        graph.query("MATCH (n) DETACH DELETE n")
        print("🗑️ 已清空数据库")

    # ------------------- 5. 批量导入节点 -------------------
    print("📥 开始批量导入节点...")
    nodes = graph_data['nodes']
    for i in range(0, len(nodes), batch_size):
        batch = nodes[i:i + batch_size]
        grouped_nodes = defaultdict(list)
        for node in batch:
            grouped_nodes[node['label']].append(node)

        for label, group in grouped_nodes.items():
            # 使用 UNWIND 批量处理
            # 注意：SET n += node.properties 会直接把 embedding 列表存入
            cypher = f"""
                UNWIND $nodes AS node
                MERGE (n:{label} {{id: node.id}})
                SET n += node.properties
                """
            graph.query(cypher, params={"nodes": group})
        print(f"✅ 节点批次完成：{i + 1} ~ {min(i + batch_size, len(nodes))}")

    # ------------------- 6. 批量导入关系 -------------------
    print("📥 开始批量导入关系...")
    edges = graph_data['edges']
    for i in range(0, len(edges), batch_size):
        batch = edges[i:i + batch_size]
        grouped_edges = defaultdict(list)
        for edge in batch:
            grouped_edges[edge['relation']].append(edge)

        for relation, group in grouped_edges.items():
            # 性能优化点：如果 id 已经有约束，MATCH 时不加 Label 也可以
            # 但如果能确定 source 是 Product，target 是 Policy，效率会更高
            cypher = f"""
                UNWIND $edges AS edge
                MATCH (s {{id: edge.source}})
                MATCH (t {{id: edge.target}})
                MERGE (s)-[r:{relation}]->(t)
                SET r += edge.properties
                """
            try:
                graph.query(cypher, params={"edges": group})
            except Exception as e:
                print(f"⚠️ 关系导入失败（relation={relation}）：{e}")

        print(f"✅ 关系批次完成：{i + 1} ~ {min(i + batch_size, len(edges))}")

    print("🎉 全部数据导入完成！")


if __name__ == "__main__":
    graph_data = generate_graph(num_customers=1000)

    output_file = "D:/PycharmProjects/ics/data/neo4j_data/neo4j_graph_data.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(graph_data, f, ensure_ascii=False, indent=2)

    print(f"🎉 数据生成完毕！总节点数: {len(graph_data['nodes'])}, 总边数: {len(graph_data['edges'])}")

    import_to_neo4j(graph_data)
    #
    # # test
    # # 正确 Cypher：传入向量，不是字符串
    # query_text = "iphone 12"
    # query_vector = model.encode(
    #     query_text,
    #     normalize_embeddings=True  # 必须和存库时一致
    # ).tolist()  # 转成 list 给 Neo4j
    # cypher_query = """
    # CALL db.index.vector.queryNodes('policy_embeddings', $top_k, $query_vector)
    # YIELD node, score
    # RETURN node.id, node.text, score
    # """
    #
    # # 执行查询（把向量当参数传进去）
    # results = graph.query(
    #     cypher_query,
    #     params={
    #         "query_vector": query_vector,
    #         "top_k": 3
    #     }
    # )
    # print(results)







