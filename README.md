# A4 · 工具故障恢复实验

**作者** 陈马烨（226040399）、李金龙（226040327）。两人共同参与项目构建和实验评估。

同一个会议室 Agent 在模型调用和工具调用预算相同的情况下，哪种恢复策略能完成更多任务、消耗更少资源，并避免重复预订？项目沿用 Stanford CS329Z 的 messages-to-text 接口、`ToolCall` 数据类型和 OpenRouter 客户端，自己实现 Agent Loop、工具执行、故障注入、三种恢复策略和独立评估器。

- [CUHK-SZ NLP Final Project A4](https://nlp-course-cuhksz.github.io/final-project.html)
- [Stanford CS329Z Assignment 1 固定版本](https://github.com/cs329z/assignment1-harness/tree/95f4cb7bfe28a27a7cf5bcb1aaaf1385eb3)

## 快速运行

本地服务器、脚本检查及回放使用 Python 3.11+ 标准库。以下命令从项目根目录执行。

~~~powershell
python -m unittest discover -s tests -v
python -m a4 demo --task dev-r01
python -m a4 demo --task dev-w01 --scenario timeout_after --policy plain_retry
python -m a4 demo --task dev-w01 --scenario timeout_after --policy bounded_repair
python -m a4 run --backend scripted --split test --out results/my-scripted
python -m a4 replay results/my-scripted/traces.jsonl
~~~

`scripted` 后端直接读取任务的标准答案并构造模型响应，用于验证工具、预算、计分和回放。比较模型行为时使用 `local` 或 `openrouter` 后端。已有结果目录应保留，重复运行请选新目录。

## 运行真实模型

### 本地 llama.cpp

归档实验使用 llama.cpp build 12843 和 Qwen2.5-0.5B-Instruct Q4_K_M。运行配置和权重校验值见 [manifest.json](results/local/manifest.json)。Windows 下将运行时解压到 .local-model/llama/，将 qwen2.5-0.5b-instruct-q4_k_m.gguf 保存为 .local-model/qwen-small.gguf。在第一个终端启动服务，第二个终端运行实验。可从 [llama.cpp 官方发布页](https://github.com/ggml-org/llama.cpp/releases/tag/b12843) 和 [Qwen 固定版本模型仓库](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) 获取依赖。

~~~powershell
$model = 'Qwen2.5-0.5B-Instruct-Q4_K_M'
& .local-model/llama/llama-server.exe -m .local-model/qwen-small.gguf --host 127.0.0.1 --port 8091 --alias $model -c 2048 -t 8 -np 1
~~~

~~~powershell
$model = 'Qwen2.5-0.5B-Instruct-Q4_K_M'
python -m a4 run --backend local --model $model --split dev --baseline-only --out results/my-local-dev
python -m a4 run --backend local --model $model --split test --out results/my-local-test
python -m a4 replay results/my-local-test/traces.jsonl
~~~

`local` 使用温度 0、分阶段 JSON Schema 和同一实验内的相同请求复用。成功收到工具结果以前，模型生成工具名与参数。成功后，模型生成最终答案。复用的逻辑调用和 token 仍计入各组预算和成本。使用 `--provenance` 可附带版本、权重 SHA-256 和启动配置 JSON。

### OpenRouter

在本机 `.env` 填写自己的密钥并设置费用上限。Stanford 的账本保存在 `.lm_cache/ledger.jsonl`，达到阈值后会在下一次调用前停止。每个试验的输出 token、模型调用和工具调用也有独立上限。

~~~powershell
python -m pip install -r requirements-openrouter.txt
Copy-Item .env.example .env
# 在编辑器中填入 OPENROUTER_API_KEY
python -m a4 run --backend openrouter --model openai/gpt-4.1-mini --split dev --limit 2 --baseline-only --out results/my-api-smoke
python -m a4 run --backend openrouter --model openai/gpt-4.1-mini --split test --out results/my-api-test
~~~

### DeepSeek 官方 API

直连后端默认使用 `deepseek-flash`（归档时为 DeepSeek-V4.1-Flash-1017），也支持 `deepseek-v4-pro`。请求关闭思考模式、使用 JSON Output，无需安装 SDK。通过环境变量传入密钥，会话结束后移除该变量。 [DeepSeek API 文档](https://api-docs.deepseek.com/api/create-chat-completion/)

~~~powershell
$secret = Read-Host 'DeepSeek API Key' -AsSecureString
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
try {
    python -m a4 run --backend deepseek --split test --include-intent-guard --deepseek-budget-usd 0.15 --out results/my-deepseek
    python -m a4 replay results/my-deepseek/traces.jsonl
} finally {
    Remove-Item Env:\DEEPSEEK_API_KEY
    Remove-Variable secret
}
~~~

`--deepseek-budget-usd` 在每次新请求前核对累计估算费用，最后一笔请求可能使累计值超过门槛。试验内复用相同请求，并将逻辑调用与 token 计入各组成本。`manifest.json` 中的 `estimated_api_peak_usd` 只统计实际发送的请求，按官方峰值费率估算，账单以 DeepSeek 平台为准。 [费率表](https://api-docs.deepseek.com/quick_start/pricing/)

### 写入意图校验

`--include-intent-guard` 把 `bounded_intent` 加入三种原策略的对照。该策略只执行原始请求中明确授权的预订，并将房间和时段逐字段核对。参数损坏时，它可用明确授权的原值修复受损字段，提交前再次校验。写入意图含糊、带条件、被否定或参数与请求不符时，Agent 会返回确认提示并记下拦截事件。这个规则覆盖规范化的单笔预订句式。

~~~powershell
python -m a4 demo --task test-w01 --policy bounded_intent --scenario invalid_value
python -m a4 run --backend local --model $model --local-output json --split test --include-intent-guard --out results/my-qwen-json
~~~

`--local-output json` 对齐 DeepSeek 的通用 JSON 模式。原始本地实验使用默认的分阶段 `schema` 模式。新增的 `intent-test` 包含 8 个使用新房间和措辞的任务，可用于独立复测。

## 实验设计

- 两个工具分别查询容量和向内存写入预订。每个试验从空状态开始。留出集包含 8 个读取任务和 8 个写入任务，使用与开发集不同的房间和措辞。
- 每种策略跑同一组 72 个任务–故障组合，另有 16 个无故障基线，共 232 次试验。每个试验最多 4 次模型调用、4 次工具调用，每次模型输出上限 128 tokens。顺序种子为 329。
- Plain Retry 对工具实际收到的载荷原样重试，至多两次。Typed Error Feedback 把错误类型、字段和提交状态交给模型。Bounded Repair 自动处理瞬时错误，按 Retry-After 推进模拟时钟，对写入使用幂等键，尝试清理字段空白，或允许模型一次仅改单字段的修复。
- 故障只在该任务的目标工具首次通过参数校验时注入。恢复率的分母是实际触发故障的试验，分子还要求之后目标工具成功并通过任务评分。全体任务成功率保留未触发故障的试验。
- 查询评分要求查过目标房间且容量答案正确。预订评分要求目标记录存在且返回确认。无副作用成功还要求零重复、零非预期写入。Token 成本用该组所有试验的 token 总数除以成功数，包含失败所耗资源。只有计费模型提供美元成本。

故障分类表、报告与海报随课程材料单独提交，不包含在本仓库。

## 结果和回放

- [真实模型留出集](results/local/summary.csv) 用于报告与海报。[脚本检查](results/scripted/summary.csv) 用于验证恢复策略能否按定义运行。初版模型试跑保存在 `results/pilot/`，它使用通用 JSON 语法和另一组任务。最终实验在开发集确定提示与输出约束后，换用新的留出任务。
- 优化对照采用 [DeepSeek 原留出集](results/deepseek/summary.csv)、[DeepSeek 新留出集](results/deepseek-intent/summary.csv)、[Qwen 通用 JSON 原留出集](results/qwen-matched-json/summary.csv) 和 [Qwen 分阶段 Schema 新留出集](results/qwen-intent/summary.csv)。
- DeepSeek 两次正式实验共 456 次试验。写入意图校验版在原留出集保持 72/72 个无副作用成功，token 成本从每次 459 降到 413。Qwen 在新留出集使用分阶段 Schema 时，意图校验版把非预期写入从 2 次降到 0。
- `manifest.json` 记录模型、运行配置、预算和试验数量。
- `summary.csv` 按策略和故障场景汇总。`summary.json` 另含按任务聚类、保留任务内配对的探索性 bootstrap 区间。总体恢复区间为描述性 Wilson 区间。
- `outcomes.csv` 提供逐试验评分，`traces.jsonl` 提供完整模型消息与回复、拟执行和实际参数、工具结果、重试事件与最终状态。
- 本地 `median_model_seconds` 使用原始请求耗时加总的中位数，复用结果仍带原始耗时。`median_harness_wall_seconds` 是实际运行耗时，受复用影响。模拟时钟只决定是否触发限流。
- 优化对照另外输出 `blocked_writes` 和 `tokens_per_clean_success`，分别记录写入拦截次数和每个无副作用成功任务使用的 token 数。

~~~powershell
python -m a4 replay results/local/traces.jsonl --trial test-w01:timeout_after:bounded_repair
~~~

Stanford 提供文件在 `cs329z_hw1/` 中保持原样，授权见 [LICENSE-STARTER](LICENSE-STARTER)。项目使用合成请求与内存状态，所有预订均为模拟记录。

## DSPy 与 MCP

主命令 `demo` 和 `run` 都支持 `--dspy-repair` 和 `--tool-transport mcp`。两个开关可以单独开启或组合使用。`--dspy-repair` 加载归档的四条示例，用于 Bounded Repair 系列策略修复容量查询的房间 ID。MCP 通过本地 stdio 执行工具，每次试验启动独立服务进程，从服务端读取最终状态进行评分。

~~~powershell
python -m pip install -r requirements-experiments.txt

# 启动 README 里的本地 llama.cpp 服务后运行
$model = 'Qwen2.5-0.5B-Instruct-Q4_K_M'
python -m a4 demo --backend local --model $model --task test-r01 --scenario invalid_value --policy bounded_intent --dspy-repair --tool-transport mcp --verbose

# 检查一次提交后超时及回执复用
python -m a4 demo --task dev-w01 --scenario timeout_after --policy bounded_intent --tool-transport mcp
~~~

DSPy 与 MCP 的对照结果归档在 `results/dspy-repair/` 和 `results/mcp-dspy-integration/`。
