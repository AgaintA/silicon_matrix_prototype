# Remote / MiniMax M2.7 Highspeed 阻塞诊断

## 结论

当前无法对 `remote + MiniMax-M2.7-highspeed` 跑出一份有效的 3 天闭环模拟报告。

不是因为本地闭环代码断了，而是因为在远程决策阶段，请求被 MiniMax 接口直接拒绝。阻塞点出现在：

`环境感知 -> 记忆检索 -> 状态更新 -> 动机映射 -> 决策`

其中前 4 环在本地都可以正常构造，但到了 `决策` 这一步，远程 `chat/completions` 调用返回了服务端错误。

## 直接证据

对当前 `.env` 中配置的模型 `MiniMax-M2.7-highspeed` 做最小请求测试时，返回：

```text
your current token plan not support model, MiniMax-M2.7-highspeed (2061)
```

对应 HTTP 状态码：

```text
500 Internal Server Error
```

因此在 `strict_llm=true` 的情况下，agent 会进入：

`remote-strict-hold`

也就是不会给出真实的远程模型决策，而是进入保守停滞状态。

## 对闭环的影响

在当前配置下，这条链路会变成：

`环境感知 -> 记忆检索 -> 状态更新 -> 动机映射 -> 远程决策报错 -> strict hold`

这意味着：

- 决策环节无法得到真实 MiniMax M2.7 输出
- 动作执行只能得到 hold / fallback 结果
- 后续反馈、偏置更新、夜间反思将不再代表真实远程模型行为
- 因而继续跑完整 3 天实验没有分析价值

## 补充验证

同一把 API Key 对 `MiniMax-M2.5-highspeed` 的最小请求测试返回 `200 OK`，说明：

- 网络连通正常
- 接口地址正常
- API Key 本身有效
- 阻塞点不是代码通路，而是当前套餐不支持 `MiniMax-M2.7-highspeed`

## 建议方案

你现在有两个可行路径：

### 方案 A

在 MiniMax 后台升级 token plan，使其支持：

`MiniMax-M2.7-highspeed`

这样可以保留你当前配置，随后再跑完整的 3 天 remote 诊断。

### 方案 B

先把模型切回：

`MiniMax-M2.5-highspeed`

因为这把 key 已经实测可用，我可以立刻帮你跑完整的 3 天 remote 闭环诊断，并输出正式报告。

## 当前状态判断

如果你的问题是：

“remote / MiniMax 为什么没跑起来？”

答案是：

不是链路实现没通，而是当前账号套餐不支持 `MiniMax-M2.7-highspeed`，所以卡在远程决策调用这一环。
