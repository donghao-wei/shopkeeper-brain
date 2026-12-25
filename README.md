# 掌柜智库 · Shopkeeper Brain

> 企业级私有知识库问答系统，基于 RAG 架构。
> 离线把产品说明书 PDF 解析、切分、向量化存进 Milvus；在线用 LangGraph 编排「商品识别 → 多路检索 → 融合 → 精排 → 生成」，答案通过 SSE 流式输出，并支持多轮对话记忆。

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688)
![Milvus](https://img.shields.io/badge/Milvus-2.5.10-00A1EA)

---

## ✨ 核心特性

- **双流水线架构**：离线「文档导入流水线」与在线「问答检索流水线」均用 LangGraph 编排，节点职责单一、可单独测试。
- **多路召回**：向量混合检索（稠密 + 稀疏）、HyDE 假设文档检索、联网搜索（MCP）三路并行。
- **融合与精排**：RRF 按排名融合本地两路结果，BGE-Reranker 交叉编码器精排，并按分数「断崖」自动截断。
- **商品级过滤**：先用大模型改写问题、消解指代，再到商品名向量库对齐标准名，避免多商品知识库串货。
- **多轮对话记忆**：会话历史存 MongoDB，支持「它怎么保养？」这类指代追问。刷新页面后自动恢复历史对话，也可一键清空会话。
- **流式输出**：FastAPI + SSE，实时推送节点进度与答案增量，前端为赛博朋克风格聊天页。
- **多模态文档**：说明书中的图片经视觉模型生成语义描述，上传 MinIO，答案可附带相关图片。
- **全链路降级**：HyDE、联网搜索、精排等任一环节失败都会降级而不是中断整条链路。

---

## 🏗 系统架构

### 导入流水线（离线）

```mermaid
flowchart LR
    A["PDF / Markdown"] --> B["入口节点"]
    B -->|PDF| C["PDF 转 Markdown<br/>MinerU 云端解析"]
    B -->|Markdown| D
    C --> D["图片处理<br/>视觉模型描述 + 上传 MinIO"]
    D --> E["语义切分"]
    E --> F["商品名识别<br/>LLM"]
    F --> G["向量化<br/>BGE-M3 稠密 + 稀疏"]
    G --> H[("Milvus")]
```

| 节点 | 作用 |
|---|---|
| 入口节点 | 校验输入，判断是 PDF 还是 Markdown，决定走哪条路径 |
| PDF 转 Markdown | 调用 MinerU 云端 API，异步提交 + 轮询（指数退避），下载并解压 Markdown 与图片 |
| 图片处理 | 视觉模型为每张图生成中文描述，图片上传 MinIO，Markdown 中的本地路径替换为网络地址（带令牌桶限速） |
| 语义切分 | 按标题层级切分，超长递归切、过短合并，保留重叠与元数据（标题、父标题、文件名） |
| 商品名识别 | 用 LLM 从文档头部识别商品名，写回每个切片，并把商品名向量化存入独立集合 |
| 向量化 | BGE-M3 一次产出稠密与稀疏向量，输入为「商品名 + 内容」拼接，分批计算 |
| 入库 | 先按商品名清理旧数据再写入 Milvus，保证重复导入的幂等性 |

### 检索流水线（在线）

```mermaid
flowchart TB
    Q["用户提问"] --> N1["商品确认<br/>问题改写 · 指代消解 · 商品名对齐"]
    N1 -->|需要澄清| ANS
    N1 --> S1["向量混合检索"]
    N1 --> S2["HyDE 检索"]
    N1 --> S3["联网搜索 MCP"]
    S1 --> RRF["RRF 融合"]
    S2 --> RRF
    RRF --> RR["Rerank 精排 + 断崖截断"]
    S3 --> RR
    RR --> ANS["答案生成<br/>SSE 流式输出"]
```

| 节点 | 作用 | 关键参数 |
|---|---|---|
| 商品确认 | LLM 结合历史改写问题、提取商品名，再到 `kb_item_names_v1` 对齐标准名 | 相似度 ≥ 0.70 直接确认；0.60 ~ 0.70 作为候选；< 0.60 视为未识别 |
| 向量混合检索 | 稠密 + 稀疏双路检索，带 `item_name` 过滤 | 权重 0.5 / 0.5，分数归一化 |
| HyDE 检索 | 让 LLM 先写一段「说明书口吻」的假设答案，再用它做向量检索，缓解口语与书面语的差异 | 失败时本路返回空 |
| 联网搜索 | 通过 MCP（Streamable HTTP）调用百炼 WebSearch | 默认 5 条，失败返回空 |
| RRF 融合 | 按排名而非分数融合本地两路结果，按 `chunk_id` 去重 | k = 60，Top 5 |
| Rerank 精排 | BGE-Reranker-large 交叉编码器重排；超长文本先压缩；按相邻分数最大落差截断 | 保留 3 ~ 10 条，落差阈值 0.15 |
| 答案生成 | 拼装参考资料 + 历史 + 商品名，流式调用 LLM；图片由代码从资料中正则提取，不依赖模型输出；答案写回 MongoDB | 上下文上限 12000 字 |

---

## 🧰 技术栈

| 类别 | 选型 |
|---|---|
| 语言 / 包管理 | Python 3.12 · uv |
| 流程编排 | LangGraph |
| Web 服务 | FastAPI · SSE · Pydantic |
| 大模型 | 通义千问（qwen-flash，DashScope OpenAI 兼容接口） |
| 向量化 | BGE-M3（稠密 + 稀疏） |
| 精排 | BGE-Reranker-large |
| 文档解析 | MinerU |
| 视觉理解 | Qwen3-VL-Flash |
| 向量数据库 | Milvus 2.5.10（+ Attu 可视化） |
| 对象存储 | MinIO |
| 文档数据库 | MongoDB |
| 联网搜索 | 阿里云百炼 WebSearch（MCP） |
| 前端 | 原生 HTML / CSS / JS（赛博朋克风格） |

---

## 🗄 数据存储

| 存储 | 内容 |
|---|---|
| **Milvus** | `kb_chunks_v1`：切片内容、标题、商品名、稠密与稀疏向量；`kb_item_names_v1`：商品名向量 |
| **MinIO** | 说明书中的图片文件 |
| **MongoDB**（库 `kb002`，集合 `chat_message`） | 对话历史：角色、文本、改写后的问题、商品名、图片；按 `session_id + ts` 建复合索引 |
| 进程内存 | SSE 队列与任务进度（重启后丢失，多实例部署需改为 Redis） |

---

## 📁 项目结构

```text
shopkeeper-brain/
├── api/                  # FastAPI 服务：文件导入服务、问答查询服务
├── common/               # 公共配置、日志、提示词模板
├── processor/
│   ├── import_processor/ # 导入流水线：状态定义、各节点、主图
│   └── query_processor/  # 检索流水线：状态定义、各节点、主图
├── page/                 # 前端页面：import.html、chat.html
├── utils/                # 工具：模型/向量库/Mongo 客户端、SSE、任务进度、限流、提示词加载等
├── test/                 # 测试
├── doc/                  # 文档
├── pyproject.toml
└── .env.example.py       # 环境变量模板
```

---

## 🚀 快速开始

### 1. 准备依赖服务

用 Docker 启动 **Milvus（含 Attu）**、**MinIO**、**MongoDB**。同时需要：

- 阿里云百炼 API Key（大模型、视觉模型、WebSearch MCP）
- MinerU API Token（PDF 解析）

### 2. 安装依赖

```bash
git clone https://github.com/donghao-wei/shopkeeper-brain.git
cd shopkeeper-brain
uv sync
```

### 3. 配置环境变量

```bash
copy .env.example.py .env      # Windows
# cp .env.example.py .env      # macOS / Linux
```

然后把 `.env` 中的占位符替换成你自己的配置。常用变量：

| 变量 | 说明 |
|---|---|
| `OPENAI_API_KEY` | 百炼 API Key（OpenAI 兼容方式调用） |
| `MCP_DASHSCOPE_BASE_URL` | 百炼 WebSearch MCP 的服务地址 |
| `MONGO_URL` / `MONGO_DB_NAME` | MongoDB 连接串与库名 |
| `BGE_RERANKER_LARGE` | 本地 BGE-Reranker 模型目录 |
| `BGE_FP16` | 是否使用半精度（可选） |

其余 Milvus、MinIO、MinerU 等配置请参考 `.env.example.py`。

> ⚠️ `.env` 已加入 `.gitignore`，请勿将真实密钥提交到仓库。

### 4. 下载模型

BGE-M3 与 BGE-Reranker-large 需要放到本地（目录已在 `.gitignore` 中忽略）：

```bash
uv run python utils/download_model/download_reranker.py
```

### 5. 启动服务

```bash
# 问答查询服务（默认端口 8001）
uv run python -m api.query_service

# 文件导入服务
uv run python -m api.file_import_service
```

也可以在 PyCharm 中直接运行对应文件。

- 问答页面：<http://127.0.0.1:8001/chat.html>
- 导入页面：`import.html`，由导入服务提供

首次请求会加载 BGE-M3、重排模型等，需要等待数十秒，之后会明显变快。

---

## 🔌 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/chat.html` | 聊天页面 |
| POST | `/query` | 提交问题。参数：`query`、`session_id`（可选）、`is_stream`；流式模式立即返回，非流式直接返回答案 |
| GET | `/stream/{session_id}` | SSE 事件流 |
| GET | `/health` | 健康检查 |
| GET | `/history/{session_id}` | 获取某会话的历史消息，用于刷新后恢复对话 |
| DELETE | `/history/{session_id}` | 清空某会话的全部历史 |

**SSE 事件类型**

| 事件 | 含义 |
|---|---|
| `ready` | 连接建立 |
| `progress` | 节点进度，包含 `done_list` 与 `running_list` |
| `delta` | 答案增量文本 |
| `final` | 最终答案与图片链接 |
| `error` | 错误信息 |

---

## 🧭 设计亮点

- **按排名融合**：不同检索路的分数量纲不同，RRF 只用排名投票，避免分数直接相加失真。
- **粗排便宜、精排昂贵**：先用向量检索大范围召回，再用交叉编码器对少量候选精排，兼顾效果与成本。
- **图片不信模型**：答案里的图片由代码从资料中提取，避免大模型编造链接。
- **没资料不调模型**：精排后无结果时直接返回提示，既省成本，也避免无依据的编造。
- **幂等导入**：入库前先清理同商品旧数据，重复导入不产生脏数据。
- **单点失败不拖垮全链路**：HyDE、联网搜索、精排各自带降级策略。

---

## 🗺 后续计划

- [X] 补充 `GET / DELETE /history/{session_id}`，前端恢复与清空历史
- [ ] 精排增加绝对分数下限，进一步过滤低相关资料
- [ ] 仅返回与答案最相关资料中的图片
- [ ] 构建评测集，量化检索与回答效果
- [ ] 任务进度与 SSE 队列迁移到 Redis，支持多实例部署
- [ ] 提供 `docker-compose` 一键启动依赖服务

---

## 📝 说明

本项目是学习与实践项目，在参考课程教程的基础上，对检索流水线（HyDE、降级策略、精排长文本处理与断崖截断等）及前端界面做了改造与扩展。
