# 架构说明

## 设计目标

JobFlow Agent 优先解决个人本地求职中的四个问题：输出必须基于真实简历、流程中断可恢复、模型降级可见、历史投递不会无限重复写入。

## 工作流状态

`JobAgentState` 是节点间的唯一契约，主要包含：

- 输入：用户、简历、JD、补充背景。
- 标识：随机 `session_id` 和确定性 `application_id`。
- 编排：计划、待执行工具、已完成工具、错误和工具轨迹。
- 产物：简历画像、JD 分析、匹配、质量门、改写、求职信和面试题。
- 可信度：幻觉事件、反思结果、模型调用轨迹和执行模式。
- 交付：报告正文和文件路径。

`session_id` 标识一次运行，用于 SQLite 检查点和恢复；`application_id` 由用户、简历和 JD 计算，用于 Chroma 幂等更新。

## 节点序列

```mermaid
stateDiagram-v2
    [*] --> ingest_inputs
    ingest_inputs --> plan_tasks
    plan_tasks --> execute_tool
    execute_tool --> execute_tool: 仍有待执行工具
    execute_tool --> reflect_outputs: 工具执行完毕
    reflect_outputs --> revise_outputs: 需要修正且未修正过
    revise_outputs --> reflect_outputs
    reflect_outputs --> persist_memory: 通过或已修正一次
    persist_memory --> export_report
    export_report --> [*]
```

修正最多执行一轮，防止反思循环失控。核心工具顺序由依赖约束校验，不把模型输出直接当作可执行指令。

## 模型边界

`LLMClient` 统一负责兼容接口、有限重试、JSON 解析和规则降级。调用记录只保留操作名、状态、模型、耗时、输入/输出字符数和 token，不记录简历、JD 或提示词正文。

当 `ALLOW_RULE_FALLBACK=true` 时，失败返回确定性结果并标记 `fallback`；关闭后抛出 `LLMCallError`，工作流停止在最近检查点。

## 数据边界

Chroma 元数据包含 `user_id`、`application_id` 和 `session_id`。同一投递再次运行时使用稳定记录 ID 执行 upsert，并删除过期分块。旧版无 `user_id` 数据只兼容到默认 `local_user`。

SQLite 使用 LangGraph `SqliteSaver`。Gradio 的本地 Agent 通过运行锁串行修改共享模型轨迹和检查点连接，避免并发请求串线。

## 失败处理

- 输入错误：向用户返回可修正的简短消息。
- 未知内部错误：页面仅显示错误编号，完整堆栈写入本地日志。
- 模型瞬时失败：客户端有限重试；仍失败时按配置降级或中断。
- 中断恢复：页面输入 `session_id`，从最近 SQLite 检查点继续。
