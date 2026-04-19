# 智能客服助手 (ICS)

基于 LangGraph + Neo4j + FastAPI 构建的多轮对话智能客服系统，支持文字和图片输入，具备问题拆解、意图路由、知识图谱查询等能力。

## 功能特性

- 多轮对话上下文管理（基于 Redis）
- 多模态输入（文字 + 图片）
- 问题改写与子问题拆解
- 意图路由（通用问答、信息查询、规则查询、操作执行、图片查询）
- 基于 Neo4j 知识图谱的结构化查询
- 向量相似度检索（Qwen3-Embedding）
- 流式响应输出
- 安全护栏（输入内容过滤）
- 前端会话列表管理（新建、切换、删除对话）

## 技术栈

| 模块 | 技术 |
|------|------|
| Agent 框架 | LangGraph |
| 后端服务 | FastAPI |
| 图数据库 | Neo4j |
| 会话存储 | Redis |
| 对象存储 | MinIO |
| 嵌入模型 | Qwen3-Embedding-0.6B |
| LLM | OpenAI 兼容接口 |
| 前端 | 原生 HTML / JS |

## 项目结构

```
ics/
├── main.py                  # FastAPI 入口，接口定义
├── utils.py                 # 工具函数（LLM 初始化、Neo4j 连接等）
├── agent/
│   ├── graph/
│   │   ├── build.py         # LangGraph 图构建
│   │   ├── nodes.py         # 各节点逻辑
│   │   └── types.py         # 状态类型定义
│   └── prompts/
│       ├── prompts.py       # Prompt 模板
│       └── template.py      # Prompt 注入工具
├── data/
│   └── create_neo4j_data.py # Neo4j 数据初始化
├── front/
│   └── static/
│       └── index.html       # 前端页面
└── Qwen3-Embedding-0.6B/    # 本地嵌入模型
```

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/your-username/ics.git
cd ics
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env` 并填写你的配置：

```bash
cp .env.example .env
```

```env
API_KEY=your_openai_api_key
BASE_URL=https://api.openai.com/v1
OPENAI_LLM_MODEL=gpt-4o

neo4j_url=neo4j+s://your-neo4j-url
neo4j_user=your_user
neo4j_password=your_password
neo4j_database=your_database

MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=admin
MINIO_SECRET_KEY=your_minio_password
MINIO_BUCKET=image
```

### 4. 启动 Redis（WSL 或本地）

```bash
redis-server
```

### 5. 启动 MinIO（WSL 或本地）

下载 MinIO：
```bash
wget https://dl.min.io/server/minio/release/linux-amd64/minio
chmod +x minio
```

启动服务：
```bash
MINIO_ROOT_USER=admin MINIO_ROOT_PASSWORD=your_minio_password ./minio server ./data --console-address ":9001"
```

- API 地址：`http://localhost:9000`
- 控制台地址：`http://localhost:9001`


上传商品图片到 MinIO：
```bash
python upload_image.py
```

### 6. 初始化 Neo4j 数据（可选）

```bash
python data/create_neo4j_data.py
```

### 7. 启动服务

```bash
python run.py
```

访问 [http://localhost:8000](http://localhost:8000) 即可使用。

## Agent 工作流

```
用户输入
   ↓
revise_question_node   # 问题改写 + 安全检查
   ↓
decompose_node         # 子问题拆解
   ↓
map_node               # 并发分发子问题
   ↓
process_single_question_node  # 意图路由 → 执行对应查询节点
   ↓
summary_node           # 汇总生成最终回答
```

### 支持的意图类型

| 意图 | 说明 |
|------|------|
| `general-query` | 通用问答 |
| `info-query` | 订单/物流信息查询（Cypher） |
| `rule-query` | 规则/政策查询（向量检索） |
| `action-query` | 操作执行（取消订单、修改地址） |
| `image-search-query` | 商品图片查询 |

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/query/stream?session_id=xxx` | 流式对话接口 |
| GET | `/sessions` | 获取所有会话列表 |
| DELETE | `/session/{session_id}` | 删除指定会话 |

## 注意事项

- Redis 默认连接 `localhost:6379`，如需修改请更新 `main.py` 中的连接配置
- MinIO 默认连接 `localhost:9000`，如需修改请更新 `.env` 中的 `MINIO_ENDPOINT`

## 淘宝爬虫

项目内置淘宝商品图片爬虫（`taobao_spider.py`），用于采集商品详情图和用户评价图，作为知识图谱的图片数据来源。

### 爬虫功能

- 基于 Playwright + playwright-stealth 模拟真实用户操作，绕过反爬虫检测
- 自动搜索商品关键词，使用 LLM 从搜索结果中筛选匹配商品
- 采集商品详情图（图文详情页图片）
- 随机采集用户评价图
- 登录状态持久化（扫码登录后自动保存 Cookie）
- 内置反检测策略：随机 User-Agent、随机窗口大小、模拟人工滚动和停留行为
- 分批爬取，每次会话最多爬取 3 个商品，会话间隔 30-60 分钟

### 使用步骤

**1. 安装 Playwright 浏览器**

```bash
playwright install chromium
```

**2. 配置商品关键词**

在 `data/` 目录下配置需要爬取的商品名称列表（`product_names`）。

**3. 运行爬虫**

```bash
python taobao_spider.py
```

首次运行会打开浏览器，需在 60 秒内手动扫码登录淘宝，登录状态保存在 `taobao_auth.json`，后续运行自动复用。

**4. 上传图片到 MinIO**

爬取完成后，图片保存在 `taobao_search_images/` 目录，执行以下命令上传到 MinIO：

```bash
python upload_image.py
```

**5. 写入 Neo4j**

```bash
python data/create_neo4j_data.py
```

### 目录结构

```
taobao_search_images/
└── 商品名称/
    ├── detail_image/   # 详情页图片
    └── reviews/        # 用户评价图片
```

### 注意事项

- `taobao_auth.json` 包含登录 Cookie，**不要提交到 Git**（已加入 `.gitignore`）
- 爬虫仅供学习和研究使用，请遵守淘宝服务条款
- 爬取频率已做限制（商品间隔 3-5 分钟，会话间隔 30-60 分钟），请勿随意调小

## License

MIT
