---
layout: default
title: 学习 mini-swe-agent 的 Harness 系统
---

# 学习 mini-swe-agent 的 Harness 系统

## 一、设计哲学与整体架构

`mini-swe-agent` 是 Princeton & Stanford SWE-bench 团队打造的极简软件工程 Agent。它剥离了传统框架中繁杂的工具注册中心、复杂记忆图和状态机，只保留最本质的 **Agent Harness 骨架**，核心设计哲学可以浓缩为 4 条：

1. **极简主义与单一工具（Bash-only）**：
   不封装几十个专用工具（如 `read_file`、`grep_tool`、`edit_file`），**`bash` 是唯一的工具**。模型像真实工程师一样用标准 Unix 命令（`ls`、`sed`、`rg`、`git`、`pytest`）完成全部操作，大幅降低工具维护成本和模型学习负担。
2. **无状态子进程执行（Stateless Execution）**：
   不维护容易卡死或污染的持久交互式 Shell 会话，每条命令都在独立子进程中执行，执行完即销毁（需要切换目录或环境变量时在命令中显式拼装，如 `cd /path && ...`）。
3. **线性消息历史即轨迹（Linear History = Trajectory）**：
   每一步只往 `self.messages` 列表末尾追加消息，传给模型的上下文就是落盘保存的完整轨迹，极大简化了调试、回放与后续 SFT/RL 微调的数据复用。
4. **3 个极简 `Protocol` 解耦（`__init__.py` L41–77）**：
   全框架只定义 3 个接口，实现彻底的依赖倒置与模块插拔：
   - **`Model`**：`query()`、`format_message()`、`format_observation_messages()`、`get_template_vars()`、`serialize()`
   - **`Environment`**：`execute(action, cwd="")`、`get_template_vars()`、`serialize()`
   - **`Agent`**：`run(task)`、`save(path, *extra_dicts)`

### 整体运行与装配流程

入口位于 `run/mini.py`（交互式 CLI）或 `run/hello_world.py`（42 行最小示例），生命周期固定为 **5 步装配 + 主循环**：

```mermaid
flowchart LR
    A["1. 配置构建<br/>YAML + CLI 递归合并"] --> B["2. Model 构建<br/>LitellmModel"]
    A --> C["3. Environment 构建<br/>Local / Docker"]
    B --> D["4. Agent 组装<br/>Default / Interactive"]
    C --> D
    D --> E["5. agent.run(task)<br/>Think → Act 循环"]
    E -->|格式错 / 人工干预| E
    E -->|Submitted / 熔断 / 崩溃| F["finally 落盘 .traj.json<br/>返回 exit_status & submission"]
```

- **多层配置合并的 `UNSET` 哨兵技巧（`run/mini.py` L72–92）**：
  支持“默认 YAML → 多个 `-c` 配置 → CLI 参数”逐层 `recursive_merge`。未传的 CLI 参数不用 `None` 占位（会误覆盖 YAML 默认值），而是使用专用的 **`UNSET`** 哨兵；对 `0` / `False` 这类合法假值显式判断 `if cost_limit is not None else UNSET`，防止 `-l 0`（禁用费用上限）被当成 `False` 吞掉。
- **可复现性内置进接口**：
  `Agent`、`Model`、`Environment` 均实现 `get_template_vars()`（向 Jinja2 模板注入运行时元数据）与 `serialize()`（递归合并三方配置和统计写入轨迹 JSON）。

---

## 二、核心控制层：`DefaultAgent` 与异常驱动状态机

> **对应源码**：`exceptions.py`（26 行）+ `agents/default.py`（190 行）

### 1. 用异常统一驱动控制流（`exceptions.py`）

不同于传统的深层 `if/elif` 返回值状态码，`mini-swe-agent` 定义了一个**自带消息载荷的异常基类 `InterruptAgentFlow(*messages: dict)`**。任意深度的调用栈（模型解析层、环境执行层、交互层）只要想打断当前步骤，直接抛出对应异常并携带要写入历史的消息：

```text
InterruptAgentFlow(*messages: dict)   # 预期内业务控制流信号
├── Submitted                         # 任务正常完成并提交最终结果
├── LimitsExceeded                    # 触发步数上限或费用上限
│   └── TimeExceeded                  # 触发时间上限
├── UserInterruption                  # 用户主动打断、拒绝命令或追加新任务
└── FormatError                       # 模型输出不合协议格式（可自愈，不立即退出）
```

### 2. 主循环的退出条件（`agents/default.py` L96–124）

```mermaid
flowchart TD
    S["step() = execute_actions(query())"] -->|正常完成| R["连续格式错误归零"]
    S -->|FormatError| F1["补记本次 API 费用<br/>连续错误计数 +1"]
    F1 -->|未超上限| F2["追加纠错提示(user)<br/>下轮模型自愈"]
    F1 -->|达到上限| F3["追加 role=exit<br/>RepeatedFormatError"]
    S -->|InterruptAgentFlow| I1["追加异常携带的 messages<br/>(Submitted/Limits/User)"]
    S -->|普通 Exception| E1["handle_uncaught_exception<br/>记录完整 traceback 到 exit"]
    E1 --> E2["重新 raise 通知上层"]
    R & F2 & F3 & I1 & E2 --> FIN["finally: save() 每步必落盘"]
    FIN --> CHK{"messages[-1].role == 'exit'?"}
    CHK -->|否| S
    CHK -->|是| END["break 退出，返回 extra"]
```

### 3. 为 Hook 钩子预留的 Think / Act 拆分（L126–157）

`DefaultAgent` 把单步执行拆为 3 个细粒度方法，方便子类通过覆写挂钩子（Hook）而无需改动主循环 `run()`：

- **`step()`**：编排单步，仅一行 `return self.execute_actions(self.query())`；
- **`query()`（Think）**：先做步数/费用/时间熔断检查 → `self.n_calls += 1` → 调 `model.query()` → 累加 `cost` → 立刻 `add_messages(message)` 入历史；
- **`execute_actions()`（Act）**：遍历 `message["extra"]["actions"]` 逐条调 `env.execute(action)` → 调 `model.format_observation_messages(..., self.get_template_vars())` 将最新步数/费用/耗时随观察结果一起喂回模型。

---

## 三、模型层（Model）

> **对应源码**：`models/litellm_model.py` + `models/utils/retry.py` + `models/utils/actions_toolcall.py`

**运行角色**：作为 LLM 的统一访问层（底层基于 **LiteLLM** 屏蔽 OpenAI、Claude、DeepSeek、本地 vLLM 等厂商的接口、异常与计费差异），在 Agent 每轮运行中负责“**发上下文拿动作**”和“**把执行结果包装回上下文**”。

### 1. 在单轮运行中的工作流

1. **发请求前预处理（`_prepare_messages_for_api`）**：剥离每条消息里的私有 `extra` 字段（防止 API 报 400），并处理 Anthropic thinking 块顺序与 Prompt Caching 标记。
2. **带重试调用 LLM（`_query` + `retry.py`）**：调用 `litellm.completion(..., tools=[BASH_TOOL])`；用 `tenacity` 按黑名单策略自动退避重试。
3. **计费与动作解析（`_calculate_cost` + `_parse_actions`）**：
   - 计算本轮费用并累计；默认严格计费，算不出费用或 `cost <= 0` 直接抛出异常 `RuntimeError`（接本地 vLLM/Ollama 时需设 `cost_tracking: "ignore_errors"` 或注册价格表；若模型不支持 Tool Calling 则换用 `LitellmTextbasedModel`）。
   - 解析 Tool Call 提取 `extra.actions`；格式不合法时把 `cost` 和原始 `response` 塞进 `FormatError` 抛出，交由 `DefaultAgent` 引导模型修正。
4. **包装观察消息（`format_observation_messages`）**：按 `observation_template` 把环境输出渲染成 `role="tool"` 消息返回。若某批动作中途被打断未全部执行，`padded_outputs` 会自动补齐缺失 `tool_call_id` 的占位消息（`action was not executed`），防止下一轮调 API 报 400。

### 2. 异常与重试策略（`retry.py` + `litellm_model.py` L50–57）

基于 `tenacity.Retrying`（默认最多 10 次，`wait_exponential(min=4, max=60)`，`reraise=True`），采用 `retry_if_not_exception_type(tuple(abort_exceptions))` 策略：

| 分类 | Exception | 处理策略 | 触发原因与说明 |
| :--- | :--- | :--- | :--- |
| **黑名单**（`abort_exceptions`） | `litellm.exceptions.AuthenticationError` | 不重试，立即终止 | API Key 缺失或鉴权失败（401）；`_query()` L72–74 会补充 `mini-extra config set` 提示后再抛出 |
| **黑名单**（`abort_exceptions`） | `litellm.exceptions.PermissionDeniedError` | 不重试，立即终止 | 账号或 Key 无权限访问目标模型/接口（403） |
| **黑名单**（`abort_exceptions`） | `litellm.exceptions.NotFoundError` | 不重试，立即终止 | 模型名或 API 端点不存在（404） |
| **黑名单**（`abort_exceptions`） | `litellm.exceptions.UnsupportedParamsError` | 不重试，立即终止 | 请求包含目标模型/厂商不支持的参数 |
| **黑名单**（`abort_exceptions`） | `litellm.exceptions.ContextWindowExceededError` | 不重试，立即终止 | 输入上下文超过模型最大窗口（不裁剪重试永远失败） |
| **黑名单**（`abort_exceptions`） | `KeyboardInterrupt` | 不重试，立即终止 | 用户手动 `Ctrl+C` 中断，需立刻响应 |
| **其他（瞬态异常）** | `RateLimitError` | 指数退避重试（≤10次） | 429 触发接口限流（不在黑名单内自动重试，超限后原样 `reraise`） |
| **其他（瞬态异常）** | `Timeout` / `APIConnectionError` | 指数退避重试（≤10次） | 网络超时或连接中断 |
| **其他（瞬态异常）** | `ServiceUnavailableError` / `InternalServerError` / `BadGatewayError` | 指数退避重试（≤10次） | 5xx 服务端与网关抖动（任何未在黑名单内的异常均同此策略） |
| **其他（模型层逻辑）** | `ValueError` / `RuntimeError` | 不进重试循环，直接抛出 | `_calculate_cost()` L112/L125：费用 `<= 0.0` 或模型未注册定价表时阻断空跑 |
| **其他（模型层逻辑）** | `FormatError` | 不进重试循环，交主循环自愈 | `query()` L89–98：Tool Call 解析失败时抛出，先补记 `cost` 与原始 `response` |

---

## 四、环境层（Environment）

> **对应源码**：`environments/local.py` + `config/default.yaml`

**运行角色**：提供命令的实际执行载体（本机 `local.py`，或替换为容器隔离的 `docker.py`），在 `execute_actions()` 中把 `action["command"]` 跑起来，返回标准观察字典 `{"output", "returncode", "exception_info"}`。

### 在单轮运行中的工作流

1. **注入防阻塞环境变量（`default.yaml` L106–112）**：合并 `PAGER=cat`、`MANPAGER=cat`、`LESS=-R`（防止 `git log`/`man` 卡在交互分页）以及 `PIP_PROGRESS_BAR=off`、`TQDM_DISABLE=1`（防止进度条刷屏烧 Token）。
2. **独立进程组无状态执行（`_run` L72–92）**：通过 `subprocess.Popen(..., shell=True, start_new_session=True)` 启动独立进程组，合并 `stderr` 到 `stdout`，并用 `utf-8` + `errors="replace"` 防止误读二进制文件触发解码崩溃。
3. **超时强杀与异常转观察（L31–41、L88–91）**：
   - 超时时用 `os.killpg(process.pid, signal.SIGKILL)` 杀掉整个进程组（不留孤儿进程），并回收超时前已打印的半截输出。
   - 命令超时或报 `OSError` 不会炸掉主循环，而是打包为 `returncode: -1` + `exception_info` 返回给模型，让模型自行调整命令。
4. **任务完成判定（`_check_finished` L45–56）**：若输出首行是 `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` 且 `returncode == 0`，把后续输出作为 `submission` 抛出 `Submitted` 异常，短路本轮剩余命令并结束 `run()` 循环。
5. **输出防爆窗截断（`default.yaml` L114–152）**：返回观察超过 `10,000` 字符时，保留前 5,000 + 省略字数提示 + 后 5,000 字符（保住尾部报错堆栈）；同时在格式纠错模板中按 `finish_reason` 区分“格式写错”与“输出触达 `max_tokens` 被截断”。

---

## 五、Agent 层：执行循环与人机交互（`InteractiveAgent`）

> **对应源码**：`agents/default.py` + `agents/interactive.py` + `agents/utils/prompt_user.py`

**运行角色**：串联 `Model` 与 `Environment` 的总控层。

### 1. 三种运行模式（终端支持随时输入指令切换）

| 模式 | 切换指令 | 运行行为 |
| :--- | :-: | :--- |
| **`confirm`**（默认） | `/c` | LLM 给出命令后暂停等待确认：用户回车则 agent 开始下一步、输入文字则作为 `UserRejection` 拒绝并反馈原因、命中 `whitelist_actions` 正则的命令自动放行 |
| **`yolo`** | `/y` | 全自动直接执行 LLM 产出的所有命令，不暂停确认 |
| **`human`** | `/u` | 跳过 LLM，每步由人类直接输入 bash 命令执行，结果同样写入对话历史供后续模型参考 |

*(配合 `prompt_user.py` 基于 `prompt_toolkit` 提供命令历史、反向搜索与 `/m` 多行输入。)*

### 2. `InteractiveAgent` 重写的 4 个方法（人工介入时机）

| 重写的方法 | 人工介入时机与运行行为 | 关键防护细节 |
| :--- | :--- | :--- |
| **`step()`**（L109–122） | 运行中随时按 `Ctrl+C` 热打断，提示用户输入纠偏意见 → 抛 `UserInterruption` 注入历史继续循环 | 不杀进程、不丢上下文 |
| **`query()`**（L58–94） | ① `human` 模式下直接把人工命令打包为 `extra.actions` 直接交给后续 `execute_actions()` 统一执行并写入历史；<br/>② 触发 `LimitsExceeded` 时提示用户输入新步数/费用上限继续跑 | 先单独 `raise TimeExceeded` 防死循环；用 `sys.stdin.isatty()` 拦截非交互 CI 环境，避免调 `input()` 报 `EOFError` |
| **`execute_actions()`**（L124–139） | ① 执行前审批拦截；<br/>② 捕获 `Submitted` 且 `confirm_exit=True` 时，询问用户直接回车退出还是输入新任务（`UserNewTask`）继续 | `try ... finally` 保证即使被拒绝或追加新任务，也先补齐所有 `tool_call_id` 观察消息再抛中断，防协议损坏 |
| **`add_messages()`**（L43–56） | 每追加消息时用 `rich` 在终端实时打印角色、步数与累计费用 | 正文打印显式设 `markup=False`，防代码中的 `[...]` 触发 `rich` 解析报错 |
