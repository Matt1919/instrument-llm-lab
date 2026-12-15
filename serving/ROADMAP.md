# 下一步研究计划 · Inference research roadmap

[已完成的实验与限制](README.md) · [交互演示](https://matt1919.github.io/instrument-llm-lab/?lang=zh#serving)

## 已验证的起点

已实现本地流式 HTTP 服务、64 和 128 token 分块预填充，并完成相同输入与到达轨迹下的 Windows 社区版 vLLM 对照。600 条请求全部成功，生成到 EOS 或 12 个 token 时均与原生基线一致。[查看结果和测量边界](../online/README.md)。

核心决策是保留整段预填充为默认路径。标称每秒 16 个请求时，128-token 分块的 P95 相邻 token 间隔由 108.53 增至 134.75 ms，吞吐量由 51.95 降至 40.61 tokens/s。vLLM 的对应结果为 31.78 ms 和 98.71 tokens/s。当前实验用的是真实回环 HTTP 与合成到达时间，尚未验证生产负载、持续容量或 Linux 原生 vLLM。

## P0 · 定位分块开销，验证混合批次

**预期成果**　判断成本主要来自分块新增的前向调用、重复聚合历史 KV、填充、无效 logits 计算还是 CPU 与 GPU 同步。交付按阶段汇总的时间表及每种策略的延迟分布。

**缺少的输入**　各步骤的实际 token 数、填充比例、gather 字节数、同步点和 GPU 时间。现有 HTTP 时间戳只能定位用户看到的停顿。

**下一步实验**　先增加分阶段 Profiler 标记，分开采样与计时。第一轮只跳过未完成提示词的词表投影和主机同步。第二轮再比较交替执行与按总 token 预算混合 prefill 和 decode。保留整段方案及固定分块作为对照，先检查取消、跨页追加和逐 token 一致。使用新的种子与长短输入组合复测。若 P95 间隔无法稳定下降或吞吐量明显回退，保留整段默认路径。

## P0 · 从短轨迹扩展到持续负载

**预期成果**　测出不同到达率下队列是否持续增长，给出 TTFT、相邻 token 间隔、超时率与有效吞吐量的关系。

**缺少的输入**　独立长文本请求集、服务延迟要求、真实匿名到达分布和正式的超时策略。当前每组只有 30 条请求，P99 完成时间等同最大值。

**下一步实验**　先用新的合成轨迹，每档预热后持续发送至少 60 秒，分开统计稳定段和排空期。交叉测试 32、128 和 256 token 输出上限及并发 1、4、8。加入断连和过载，保存所有错误。每档重复五次，以整条轨迹为重采样单位。没有正式延迟约束时只报告曲线，不承诺线上容量。

## P1 · 受限显存下的分页与前缀复用

**预期成果**　找出分页相对紧凑固定池真正节省分配的负载范围，并区分共享前缀命中、换出与稠密 gather 的成本。

**缺少的输入**　动态准入、取消和内存不足时的回压处理，带租户隔离的前缀键、引用计数与写时复制测试。在线调度不能预先读取未来请求。

**下一步实验**　同预算比较紧凑固定槽位与 8、16、32 token 分页，先禁用前缀复用，再加入 LRU。独立变化前缀长度和命中概率。报告池分配、峰值活跃显存、内部碎片、拒绝率、TTFT 和 gather 时间。注入取消、跨页追加、过期键与不同租户的重复前缀。要求无跨请求污染、退出后全部回收。若仅在合成长度偏斜下受益，限定结论范围。

## P1 · Linux vLLM 独立复测

**预期成果**　区分操作系统、框架版本、CUDA Graphs 和批处理策略各自带来的差异。

**缺少的输入**　可用的 Linux CUDA 环境、同版原生 vLLM 及第二种 GPU。本轮对照采用 Windows 社区移植版，两个环境的 CUDA 和 Transformers 版本不同。

**下一步实验**　在同一 Linux 主机依次测自研、vLLM eager、vLLM 默认图回放，固定权重哈希、token、到达轨迹、KV 预算和输出上限。交换运行顺序，单列冷启动与预热后指标。原有四组 GQA 复测按显卡型号独立报告。

## P2 · 再决定是否开发专用算子或扩展多卡

**预期成果**　把实现成本投入到可重复的瓶颈上。

**缺少的输入**　多负载下的 GPU 时间分解、数值误差门槛和多卡资源。

**下一步实验**　若稠密 gather 在多个负载下占据主要开销，先做直接读取页表的注意力原型，并与当前 SDPA 逐层比较。否则优先处理实测占比更高的路径。取得第二张 GPU 后再单独评估张量并行与通信耗时。

## Primary references and scope

| Study | Relevant evidence | Boundary here |
|---|---|---|
| [Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu) | The abstract describes scheduling individual iterations and selectively batching operations. | Our queue is a single-device burst with separate prefill steps. |
| [PagedAttention, 2023](https://arxiv.org/abs/2309.06180) | The abstract motivates block-based KV management to reduce fragmentation and support sharing. | Our store gathers dense tensors before SDPA and does not share pages. |
| [Sarathi-Serve, 2024](https://arxiv.org/abs/2403.02310) | The abstract motivates chunked prefill to reduce stalls during decode. | The current scheduler alternates separate forwards. Mixed prefill and decode remains open. No result from these papers is a baseline measurement on this machine. |
