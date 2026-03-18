# Chat 项目说明（独立对话引擎）

本项目是一个可独立运行的本地聊天 Agent，面向本地 Ollama / OpenAI 兼容接口。它提供多轮对话、长回复分段生成、短期记忆、长期记忆、可选 RAG.

---

## 1. 快速开始

### 运行

在当前目录执行：

```bash
python agent.py
```

### 基础命令

- `/help`：查看命令
- `/status`：查看运行状态
- `/debug_view`：查看最近一次完整链路快照
- `/history`：查看当前短期消息窗口
- `/quit` 或 `/exit`：退出

---

## 2. 项目架构

### 核心文件职责

- `agent.py`
  - 主编排器和入口
  - 管理短期 history、长期记忆 recall、RAG、路由、归档、调试信息
- `user.py`
  - CLI 命令解析与交互入口
- `scheduler.py`
  - normal / long 路由决策
- `llm_output.py`
  - 长回复分段输出（longform）
- `memory_rag.py`
  - 长期记忆实现（notes + docs 双层结构）
- `RAG.py`
  - 文档型 RAG 检索引擎
- `agent_basic.py`
  - OpenAI 兼容模型调用封装
- `config.py`
  - 所有核心参数的统一配置入口

### 数据目录

- `memory/notes.jsonl`：长期记忆 note 条目
- `memory/docs.jsonl`：长期记忆正文归档
- `memory/note_texts.json`：note 注入文本缓存
- `memory/note_ids.json`：向量索引行号对应的 note id
- `memory/note_meta.json`：向量索引对应的 note 元数据缓存
- `memory/meta.json`：缓存签名，用来判断是否需要重建索引
- `RAG/`：RAG 文档目录

---

## 3. 主流程（从输入到输出）

`user.py -> App.chat()` 的主链路如下：

1. 用户输入进入 `agent.py::App.chat`
2. 如果是低信息输入（如 `hello`、`thanks`），优先走轻量回答
3. 否则进入主链路：
   - `probe`：对长期记忆做快速相似度探测
   - `reflect`：判断这轮是否值得做长期记忆 recall
   - `scheduler`：选择 `normal` 或 `long`
   - `recall`：从长期记忆中召回 notes / docs
   - 可选 `RAG`
4. 生成回答（normal 单轮 or longform 分段）
5. 输出清洗与内部信息泄漏检测
6. 写入短期消息窗口
7. 当短期 turn 超过上限时，旧 turn 会被异步归档到长期记忆
8. 退出会话时，对剩余高价值 turn 做 finalize 归档

---

## 4. 记忆模型说明

### 短期记忆

短期记忆就是当前 prompt 中的消息窗口，形式仍然是标准消息列表：

- system prompt
- runtime state/meta
- memory summary slot
- 最近若干 user / assistant 消息

短期记忆负责当前上下文，不负责长期沉淀。

### 长期记忆

长期记忆由 `memory_rag.py` 管理，分为两层：

- `notes.jsonl`：稀疏 note，适合 recall 注入
- `docs.jsonl`：正文归档，适合需要更深内容时提取 chunk

当前版本里，长期记忆主要来源于：

- 短期 turn 被挤出窗口后触发的异步归档
- 会话结束时的 finalize 归档

### 关于 `response_internal_leak_detected`

`/debug_view` 里的这个字段表示：

- `false`：模型回答中没有检测到内部控制信息泄漏
- `true`：回答里出现了类似 memory/reflect/scheduler/score 之类内部词汇，系统可能会重试或清洗

它只反映“回答是否把内部机制说漏嘴”，不代表长期记忆是否工作。

---

## 5. 运行时命令

### system prompt

- `/system <text>`：设置单行 system prompt
- `/system """ ... """`：多行注入 system prompt
- `/system-show`：查看当前 system prompt
- `/system-clear`：清空 system prompt

### 模式与路由

- `/long_mode <auto|on|off>`：控制长回复模式
- `/quick_mode <on|off>`：控制低信息输入是否走轻量快路由
- `/rag [ON|OFF]`：切换 RAG
- `/rag_k <1-10>`：设置 RAG 检索条数

### 调试与维护

- `/status`：查看状态
- `/debug_view`：查看最近一次完整链路快照
- `/profile`：根据长期记忆生成画像
- `/memory_clear`：清空长期记忆
- `/refresh_rag`：刷新 RAG 索引
- `/clear_rag_cache`：清空 RAG 缓存
- `/save [file]`、`/load <file>`：会话保存 / 加载

---

## 6. `config.py` 参数详解

下面按模块说明主要配置项的作用、常见调法，以及过大或过小时会发生什么。

### 6.1 Server / Auth

#### `OPENAI_BASE_URL`
模型接口地址。通常指向本地 Ollama 的 OpenAI 兼容端口，例如：

```python
OPENAI_BASE_URL = "http://127.0.0.1:11434/v1"
```

如果你换成别的 OpenAI 兼容服务，也改这里。

#### `OPENAI_API_KEY`
兼容字段。对本地 Ollama 常常只是占位符。

---

### 6.2 主回答模型

#### `MAIN_MODEL`
主模型名。所有正常回答、长回复生成，默认都使用它。

#### `MAIN_TEMPERATURE`
主回答采样温度。越高越发散，越低越保守。

常见建议：
- 日常聊天：`0.6 ~ 0.8`
- 技术问答：`0.2 ~ 0.6`
- 需要稳定格式：更低一些

#### `MAIN_TOP_P`
核采样参数。通常和 temperature 一起调。

#### `MAIN_REPEAT_PENALTY`
重复惩罚。太低会啰嗦，太高可能让模型说话变形。

---

### 6.3 token 预算

#### `MAIN_MAX_TOKENS_NORMAL`
普通单轮回答最大 token 数。

调大：回答更长，但更慢。
调小：更快，但容易没说完。

#### `MAIN_MAX_TOKENS_QUICK`
轻量快路由的最大 token 数。

用于问候、感谢、很短的输入。太大没必要，太小则可能过于生硬。

---

### 6.4 长回复分段生成（longform）

#### `LONGFORM_TOTAL_MAX_TOKENS`
长回复总 token 上限。整个分段流程的总预算。

#### `LONGFORM_CHUNK_MAX_TOKENS`
每个分段的 token 上限。

#### `LONGFORM_MAX_ROUNDS`
长回复最多迭代多少轮。防止模型没完没了。

#### `LONGFORM_STOP_MARK`
分段生成结束标记。内部使用，别乱改成常见文本。

#### `LONGFORM_MIN_CHARS`
用于 review/继续生成判断的最低字符数目标。

#### `LONGFORM_MIN_SECTIONS`
长回复至少希望覆盖多少个部分。

#### `LONGFORM_MIN_EXAMPLES`
长回复里期望至少包含多少个例子。

这些阈值太高，模型会倾向继续写，速度更慢。太低，longform 就会变得名不副实。

---

### 6.5 路由与决策

#### `ROUTER_ENABLED`
是否启用路由决策。开启后会判断走 `normal` 还是 `long`。

#### `ROUTER_MODEL`
路由决策用的模型，默认和主模型一致。

#### `ROUTER_TEMPERATURE` / `ROUTER_TOP_P` / `ROUTER_REPEAT_PENALTY` / `ROUTER_MAX_TOKENS`
兼容旧字段，保留即可。

#### `MAIN_DECISION_TEMPERATURE`
#### `MAIN_DECISION_TOP_P`
#### `MAIN_DECISION_REPEAT_PENALTY`
#### `MAIN_DECISION_MAX_TOKENS`
当前实际更重要的是这组参数，用于前置 JSON 决策。

建议保持非常保守：
- `temperature = 0.0`
- `top_p = 1.0`

因为你要的是稳定决策，不是创作比赛。

#### `ROUTER_HYBRID`
是否对短输入直接跳过路由器，减少额外耗时。

#### `ROUTER_SKIP_IF_LEN_LE`
当用户输入长度小于等于这个值时，直接跳过路由器。

太小，很多简单问题还会去跑决策。太大，则可能错过真正该 long 的请求。

---

### 6.6 RAG 默认配置

#### `RAG_ENABLED_DEFAULT`
启动时是否默认开启 RAG。

#### `DEFAULT_RAG_K`
默认从 RAG 检索多少条文档片段。

过大容易把 prompt 撑脏，过小可能召回不够。

#### `RAG_FOLDER`
RAG 文档目录。

#### `DEFAULT_RAG_EMBEDDING_MODEL`
RAG 用的 embedding 模型名。

#### `RAG_EMBEDDING_MODEL_URL`
embedding 接口地址，通常与 `OPENAI_BASE_URL` 相同。

#### `RAG_CHUNK_THRESHOLD`
RAG 文档切块阈值，按字符数切。

#### `EMBEDDING_BATCH_SIZE`
embedding 批量大小。大一点通常更快，但更吃内存。

#### `EMBEDDING_THREAD_NUMBER`
embedding 并行线程数。

---

### 6.7 长期记忆总开关与基本参数

#### `DEFAULT_MEMORY_K`
长期记忆召回时最多取多少条 note。

一般 `3 ~ 6` 比较稳。太多会污染 prompt。

#### `MEMORY_FOLDER`
长期记忆存储目录。

目录里常见文件：
- `notes.jsonl`
- `docs.jsonl`
- `note_texts.json`
- `note_ids.json`
- `note_meta.json`
- `meta.json`

---

### 6.8 短期记忆窗口

#### `SHORT_MEMORY_MAX_MESSAGES`
短期 prompt 消息总上限。

当前实现中，这个值会被拆成：
- 固定系统槽位
- 会话消息槽位
- turn 级短期窗口 cap

如果你把它调太小，会很快 pop，长期记忆更频繁地接到归档任务。调太大则 prompt 会越来越重。

---

### 6.9 用户默认模式

#### `LONG_REPLY_MODE_DEFAULT`
用户默认长回复模式：
- `auto`
- `on`
- `off`

#### `QUICK_REPLY_MODE_DEFAULT`
低信息输入是否默认走快路由：
- `on`
- `off`

如果你正在测试完整链路，通常会把 `QUICK_REPLY_MODE_DEFAULT` 设成 `off`，免得系统擅自抄近路。

---

### 6.10 reflect 阶段

#### `REFLECT_ENABLED`
是否启用隐藏 reflect 阶段。

#### `REFLECT_MAX_TOKENS`
reflect 决策最大 token 数。通常很小就够。

#### `REFLECT_NO_TOKEN`
reflect 不需要 recall 时输出的控制 token。

#### `REFLECT_MEM_PREFIX`
reflect 需要 recall 时输出的前缀，例如 `@MEM some query`。

reflect 的目标不是回答问题，而是判断：
- 这轮值不值得查长期记忆
- 应该用什么 recall query

---

### 6.11 用户侧 RAG 触发控制

#### `USER_RAG_MIN_QUERY_LEN`
用户问题短于这个长度时，不轻易触发 RAG。

这是个保守门槛，避免太短的问题也去查文档。

---

### 6.12 长期记忆写入与注入参数

#### `MEMORY_NOTE_MIN_CHARS`
assistant 输出达到这个长度后，更容易创建 note。

#### `MEMORY_DOC_ARCHIVE_MIN_CHARS`
assistant 输出达到这个长度后，更容易归档 doc 正文。

#### `MEMORY_DOC_CHUNK_CHARS`
长期记忆 doc 的切块大小。

#### `MEMORY_INJECT_MAX_CHARS`
每次 recall 注入到 prompt 中的 note 文本总预算。

#### `MEMORY_DOC_INJECT_MAX_CHARS`
每次 recall 注入到 prompt 中的 doc chunk 总预算。

这些参数控制的是“记多少”和“塞多少”。如果你觉得 prompt 太脏，先别怪模型，先看看这些预算是不是太松。

---

### 6.13 长期记忆召回阈值

#### `MEMORY_PROBE_THRESHOLD`
快速 probe 阶段的相似度阈值。高于它时，说明这轮“可能值得 recall”。

#### `MEMORY_RECALL_MIN_SCORE`
真正 recall 时，top1 至少要达到的最低分。

#### `MEMORY_RECALL_MIN_GAP`
召回候选 top1 与 top2 的最小差距。目的是避免结果太模糊。

#### `MEMORY_DOC_RECALL_MIN_SCORE`
只有当匹配足够强时，才进一步拉取 doc chunk。

这几项是 recall 是否生效的关键。太严格会看起来“失忆”，太宽松则会把不相干的旧内容拉进 prompt。

---

### 6.14 recall 摘要槽压缩

#### `MEMORY_SUMMARY_MAX_ITEMS`
最多往 memory slot 放多少条 recall 摘要。

#### `MEMORY_SUMMARY_ITEM_MAX_CHARS`
每条摘要最多保留多少字符。

这是 prompt 卫生参数。太大了，memory slot 会越来越像垃圾堆。

---

### 6.15 空响应与内部泄漏重试

#### `RESPONSE_EMPTY_RETRY_ENABLED`
当输出经过清洗后变空时，是否做一次安全重试。

用于兜底，不建议轻易关掉。

---

### 6.16 轻量缓存

#### `SCHEDULER_CACHE_SIZE`
路由决策缓存大小。

#### `REFLECT_CACHE_SIZE`
reflect 结果缓存大小。

#### `RECALL_RESULT_CACHE_SIZE`
recall 结果缓存大小。

#### `PROBE_CACHE_SIZE`
probe 缓存大小。

#### `PROBE_CACHE_TTL_S`
probe 缓存有效期。

#### `RECALL_CACHE_TTL_S`
recall 缓存有效期。

这些缓存用于减少重复问题的开销。调太小，命中率低。调太大，容易让旧状态残留得久一点。

---

### 6.17 Debug / Logging

#### `DEBUG`
基础调试开关。当前项目更推荐直接用 `/debug_view` 看链路快照。

---

### 6.18 Ollama 连接细节

#### `OLLAMA_KEEP_ALIVE`
让 Ollama 尽量保温模型，减少重复冷启动的延迟。

---

## 7. 调试建议

当你觉得回复异常时，优先执行：

1. 问一个问题
2. 输入 `/debug_view`
3. 重点看这些字段：
   - `route_type`
   - `reflect.need_recall`
   - `reflect.gate_reason`
   - `recall.should_recall`
   - `recall.block_reason`
   - `response_internal_leak_detected`
   - `short_term_memory`
   - `archive`
   - `timing_ms`

### 常见排查方向

#### 情况 A：为什么没 recall
看：
- `reflect.gate_reason`
- `recall.block_reason`
- `top_scores`

#### 情况 B：为什么长期记忆没写进去
看：
- `archive.pending_jobs`
- `archive.jobs_processed`
- `last_status`

#### 情况 C：为什么回答看起来像漏了内部信息
看：
- `response_internal_leak_detected`

---

## 8. 当前实现特性说明

- 低信息输入（如 hello）默认可走轻量路由
- code-like 输入会阻断长期记忆 recall，避免污染代码问答
- 长期记忆归档与短期窗口分离，降低 prompt 重叠
- 显式偏好 / 项目信息会更容易被判定为长期记忆候选
- 对个性化问题，长期记忆歧义过滤会略微放宽一点，避免明明像在问自己偏好却被差一点的分数卡死
- 对显式“记住 / 偏好 / 项目”类输入，note 摘要会优先参考用户文本，减少 assistant 跑偏时污染长期记忆

---

## 9. 最小依赖说明

本项目至少依赖：

- Python 3.10+
- 本地 Ollama 或其它 OpenAI 兼容服务
- `openai` Python SDK
- 若启用向量记忆 / RAG，则还需要对应 embedding 依赖与本地模型能力

如果你只是先跑通主聊天链路，先确保：

- `OPENAI_BASE_URL` 正确
- `MAIN_MODEL` 名称正确
- 模型服务已经启动

然后再慢慢折腾长短期记忆、RAG 和各种阈值。毕竟先让它活着，比让它优雅地复杂更重要。
