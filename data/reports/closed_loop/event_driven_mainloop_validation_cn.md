# Event-Driven 主链路验证

## 验证前提

- 运行链路：主应用 `backend.app.advance_world()`
- mind mode：`ollama`
- model：`qwen3:4b`
- strict_llm：`true`
- decision_cadence：`20`

本次验证的目标不是完整跑长实验，而是确认新的主链路是否真的具备以下能力：

- 启动时生成 plan
- 在 plan 有效期内复用 plan，而不是每 tick 重问
- 在社交 / 危险等关键事件出现时触发重规划

## 结论

代码架构层面已经跑通：

- `boot` 会触发首次规划
- `task-complete` 会触发再次规划
- `social-arrival` 会触发社交中断
- `danger-shift` 会触发危险中断

也就是说：

`Interrupt -> Plan Cache -> Executor`

这条新链路在主应用运行时已经真实存在，不再是概念上的重构。

## 当前剩余问题

在这台机器和当前本地模型组合下，`qwen3:4b` 的 planner 稳定性还不够高。

验证中出现的现象是：

- 中断原因会正确变化
- 当前 plan 会被更新
- 但许多 plan 仍然退化为 `ollama-strict-hold`
- 因此执行结果往往是 `rest`

这说明现在的问题已经不是“架构没接上”，而是：

- 本地 planner 质量 / 速度不足
- strict 模式下，失败时会保守停住

## 这次验证证明了什么

证明了两件关键的事：

### 1. 架构正确

新的系统已经不再是“每 tick 都问一次脑子”，而是：

- 平时执行缓存计划
- 关键事件发生时才重新规划

### 2. 模型能力是当前瓶颈

现在限制系统表现的主要因素，已经从代码结构，转移到了：

- 本地模型的规划稳定性
- 本地模型的响应速度

## 建议下一步

如果继续沿当前方向推进，优先级应该是：

1. 针对本地 planner 再缩短 prompt
2. 放宽 strict 模式，允许局部 rule takeover
3. 或切到更适合结构化 planning 的本地模型

## 一句话总结

主链路的“脑部分层 + 事件驱动”已经接通了，但本地 `qwen3:4b` 还不足以稳定担任这个 planner，需要继续调模型或调 prompt。
