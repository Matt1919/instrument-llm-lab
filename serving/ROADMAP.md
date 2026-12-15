# 下一步研究计划 · Inference research roadmap

[已完成的实验与限制](README.md) · [交互演示](https://matt1919.github.io/instrument-llm-lab/?lang=zh#serving)

## 已验证的起点

第一阶段完成了注意力算子分析、连续补位、分页 KV 存储和离线容量规划。混合上限的突发负载下，连续补位相对固定分批提升了 55.9% 的吞吐量。预先知道全部请求时，缩小固定池与使用分页都能将该负载的 KV 池分配降至 32 MiB。当前仅验证单卡、一次性入队和有限生成长度。以下项目尚未完成，数字是验收条件或拟议实验配置。

## P0 · 连续到达与分块预填充

**预期成果**　给出满足首 token 和相邻 token 延迟约束时的最大持续吞吐量，解释长提示词插队会让正在生成的请求等待多久。交付到达轨迹、逐 token 时间戳、延迟分布和可重跑脚本。

**缺少的输入**　真实到达分布、服务延迟目标和独立长短请求集。先用带种子的合成到达轨迹，分别标记测量和模拟部分。没有约定服务目标时报告完整曲线。

**下一步实验**　先在现有 RTX 5070 上建立带时间戳的队列，保持模型、请求顺序与输出上限一致。依次比较固定分批、当前整段补位、64 和 128 token 分块预填充。分别测试低、中、高到达率与短时突发。每个配置运行五个独立种子，报告排队、TTFT、逐 token 间隔的 P50/P95/P99、完成率和吞吐量。保留取消、超时和未完成请求。先确认逐 token 一致和无饥饿，再比较性能。如果分块持续拖慢吞吐且未改善尾延迟，保留整段补位。

## P1 · 受限显存下的分页与前缀复用

**预期成果**　找出分页相对紧凑固定池真正节省分配的负载范围，并区分共享前缀命中、换出与稠密 gather 的成本。

**缺少的输入**　动态准入、取消和内存不足时的回压处理，带租户隔离的前缀键、引用计数与写时复制测试。在线调度不能预先读取未来请求。

**下一步实验**　同预算比较紧凑固定槽位与 8、16、32 token 分页，先禁用前缀复用，再加入 LRU。独立变化前缀长度和命中概率。报告池分配、峰值活跃显存、内部碎片、拒绝率、TTFT 和 gather 时间。注入取消、跨页追加、过期键与不同租户的重复前缀。要求无跨请求污染、退出后全部回收。若仅在合成长度偏斜下受益，限定结论范围。

## P1 · 独立复测与 vLLM 对照

**预期成果**　给出当前实现和成熟服务框架在相同工作负载下的差距，判断当前观察到的 GQA 路径是否可迁移。

**缺少的输入**　能运行同一权重的隔离 Linux CUDA 环境、固定 vLLM 版本和第二种 GPU。当前没有在其他设备上验证。

**下一步实验**　先做零排队与并发四路对照，固定 tokenizer、权重、精度、输入 token、EOS、最大输出及计时边界。分别记录冷启动和预热后指标。复测四组 SDPA 路径，补充 128、512、1,728 token 输入。若平台改变了算子选择，按平台分别报告。

## P2 · 再决定是否开发专用算子或扩展多卡

**预期成果**　把实现成本投入到可重复的瓶颈上。

**缺少的输入**　多负载下的 GPU 时间分解、数值误差门槛和多卡资源。

**下一步实验**　若稠密 gather 在多个负载下占据主要开销，先做直接读取页表的注意力原型，并与当前 SDPA 逐层比较。否则优先处理实测占比更高的路径。取得第二张 GPU 后再单独评估张量并行与通信耗时。

## Primary references and scope

| Study | Relevant evidence | Boundary here |
|---|---|---|
| [Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu) | The abstract describes scheduling individual iterations and selectively batching operations. | Our queue is a single-device burst with separate prefill steps. |
| [PagedAttention, 2023](https://arxiv.org/abs/2309.06180) | The abstract motivates block-based KV management to reduce fragmentation and support sharing. | Our store gathers dense tensors before SDPA and does not share pages. |
| [Sarathi-Serve, 2024](https://arxiv.org/abs/2403.02310) | The abstract motivates chunked prefill to reduce stalls during decode. | Chunking is a proposed comparison. No result from these papers is a baseline measurement on this machine. |
