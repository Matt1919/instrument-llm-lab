# 用小模型读精密仪器手册

**[分页注意力与多步流式推理](paged-gqa/streaming/)** · [客户端计时](paged-gqa/streaming/results/prefill/http.csv) · [离线交互报告](paged-gqa/streaming/index.html)

在一张 RTX 5070 上，Qwen2.5-1.5B 的 720 次 HTTP 请求均与参考输出逐个词元一致。与本轮重测的原服务相比，合并变长提示词并用 CUDA Graph 回放分页解码后，突发请求的首词延迟 P95 从 854 ms 降到 346 ms。实验另设同样使用图回放的 PyTorch 对照，便于区分自定义内核与整条推理流程的收益。

[分页 GQA 内核](paged-gqa/) · [打开中文演示](https://matt1919.github.io/instrument-llm-lab/?lang=zh) · [English README](README.md) · [实验记录](EXPERIMENTS.md) · [题库和资料来源](data/README.md)

万用表切到 2 A 档后，频率计的上限还是 10 kHz 吗？HMC8012 的规格表写的是 **5 kHz**。在 [R11](https://matt1919.github.io/instrument-llm-lab/?lang=zh&case=R11&mode=nf4-solo#cases) 这道题里，4 位量化模型把相邻档位的 10 kHz 填进了记录。答案能正常导入，数值却错了。

我在一张 RTX 5070 上研究了推理性能和输出质量。把模型压到 4 位能省多少显存，会改错哪些答案？让一个小模型先猜下一个 token，再由主模型检查，能不能让使用者更快拿到答案？连续查阅同一份手册时，复用前缀能节省多少时间？

[![交互式推理实验主页和 RTX 5070 实测吞吐量](figures/demo.png)](https://matt1919.github.io/instrument-llm-lab/?lang=zh)

## 分页解码的算子测试

一批四条请求中有一条带长手册。普通调用下，直接按页读取 KV 的单遍内核每层用时 58.9 微秒，整页收集后使用折叠查询头的 PyTorch SDPA 用时 239.6 微秒。分段计算在 CUDA Graph 回放时更快，普通调用时更慢。下方的在线测试仍使用原服务。

[内核和测试](paged-gqa/) · [逐组计时](https://matt1919.github.io/instrument-llm-lab/paged-gqa/) · [前期性能分析和语法约束实验](diagnostics/README.zh-CN.md)

## 网页上可以看什么

默认英文，右上角可切换中文。网页回放已经测过的请求，保留原始回答。每题都能追溯到是德、日置或罗德与施瓦茨的文档和 PDF 页码。实测输入是英文资料片段和中文问题，英文译文只用于展示。

- [看速度](https://matt1919.github.io/instrument-llm-lab/?lang=zh#results)。切换两批运行、原来的 24 题和追加的 8 题，查看吞吐量、首个 token 写入时间、慢请求耗时和草稿接受率。
- [看说明文字](https://matt1919.github.io/instrument-llm-lab/?lang=zh&case=T03&mode=nf4-solo#cases)。T03 的四个数字都填对了，中文说明却把“天”写成“小时”。因此另做了[十道记录修改题的文字复核](results/note-review.md)。
- [看所有版本都答错的题](https://matt1919.github.io/instrument-llm-lab/?lang=zh&case=F06&mode=v7#cases)。F06 要从快速切到中速，模型仍然返回快速模式的参数。加速保留了原答案，也保留了错误。

44 道题中有 12 道用于开发，24 道用于原测试，8 道基于原资料追加。程序直接提供相关资料，检验模型能否读对表格中的条件并输出指定类型的 JSON。实验没有评估 PDF 检索、OCR 和仪器控制。

## 在线推理与 vLLM 对照

[切换负载与延迟指标](https://matt1919.github.io/instrument-llm-lab/?lang=zh#online) · [实验报告和原始轨迹](online/README.md) · [下一步计划](serving/ROADMAP.md)

用同一块 RTX 5070 和 Qwen2.5-1.5B FP16 跑了 **600 条本机 HTTP 流式请求**。每条轨迹按预设时间发出六个请求，第二个携带约 1,720 个 token 的手册。所有生成序列与原生逐请求基线一致，核对至 EOS 或 12 个 token。

在标称每秒 16 个请求的短时测试中，整段补位、128-token 分块和 vLLM 的吞吐量分别为 **51.95、40.61 和 98.71 tokens/s**，P95 相邻 token 间隔分别为 108.53、134.75 和 31.78 ms。自研实现暂时保留整段预填充为默认策略。突发场景下，64-token 分块降低了极端长间隔，但 P95 和吞吐量均变差。

到达时间为合成轨迹，测量包含本机 HTTP 和排队，不含分词。vLLM 为 Windows 社区版，使用相同权重和客户端，CUDA 构建和内核不同。短时吞吐量不能直接作为持续服务容量。

## 批处理和显存分配

[交互演示](https://matt1919.github.io/instrument-llm-lab/?lang=zh#serving) · [运行时代码与实验数据](serving/README.md) · [下一步研究计划](serving/ROADMAP.md)

24 个请求同时到达，输出上限长短不一。把固定四路分批改成空位连续补入后，吞吐量从 **68.91 提高到 107.44 tokens/s**，含排队的 P95 完成时间从 **4.26 秒降到 2.71 秒**。两种负载、四种策略、三轮共 384 条生成序列均与原生逐请求贪心解码一致，比较截至结束符或输出上限。另一组 8 题都生成 12 个 token，两种调度执行顺序相同。

单独测量 KV 池时，按已知请求上限缩小固定槽位或使用 16-token 分页，都能把混合负载下的实际分配从 56 降至 32 MiB。分页在长短差异大的合成负载上进一步节省了空间。这里统计的是 KV 池分配量，未计入模型权重和临时张量。

## 加速来自哪里

第一版每轮最多猜 4 个 token，主模型接受了 **72.6%**，完整请求的吞吐量却从 **23.5 降到 18.5 tokens/s**。[12 道开发题的分段计时](experiments/profile/v1/requests.jsonl)显示，批量验证省下约 10 秒主模型计算，草稿模型却花了 13.88 秒。显式裁剪缓存合计只用了约 22 毫秒。

后续先缩短草稿窗口，再分别测试动态窗口、量化草稿、减少层数和 CUDA Graphs。最后补上同样开启图回放的普通解码，分清两项优化各自的效果。

| 低负载启动，主模型均为 FP16 | 输出 tokens/s | 首次写入中位数 | 整体耗时 P95 | 草稿接受率 |
|---|---:|---:|---:|---:|
| 普通解码 | 34.71 | 33.3 ms | 1,560 ms | — |
| V2，每轮猜 1 个 token | 34.57 | 91.2 ms | 1,662 ms | 88.00% |
| 单步草稿，固定缓存 | 36.47 | 85.4 ms | 1,617 ms | 87.75% |
| 普通解码加图回放 | 98.97 | 34.1 ms | 544 ms | — |
| V7，单步草稿加图回放 | **101.29** | 70.4 ms | **538 ms** | 87.75% |

[同一批 24 道题，每题两次，单请求运行](experiments/runs/retest/summary.json)。固定缓存后，只开启图回放，推测解码吞吐量升至原来的 **2.78 倍**。双方都开启图回放后，推测解码平均快 **2.35%**，按题配对抽样的 95% 区间为 **−1.45% 到 +5.12%**。48 次请求中有 29 次更快，首次写入却多等了约 36 毫秒。这个样本还不足以说明推测解码稳定更快。

八种速度配置的输出 token 和停止条件逐条一致。每轮原题通过 **22/24**，追加题通过 **4/8**。追加题复用了已有资料，样本也很小。完整数据见[两次运行记录](experiments/runs/)。

## 共享手册的前缀缓存

[切换缓存长度看实测](https://matt1919.github.io/instrument-llm-lab/?lang=zh#prefix) · [实验设计、代码与原始数据](prefix/README.md)

最初的复测里，只复用 1 个 token 就快了约 100 ms。为了找出原因，我让模型完整计算相同的输入，只改变 SDPA 处理因果掩码的方式。完全不缓存时，首 token 延迟中位数就从 229.23 ms 降到 124.96 ms。此时再缓存 1 个 token，耗时 126.44 ms，几乎没有收益。

统一使用显式掩码后，复用 **1,692 个 token** 仍将首 token 延迟中位数从 **124.96 ms 降到 28.26 ms，降低 77.4%**。24 道题随机交错运行三轮，按题配对后节省时间的中位数为 97.64 ms，按题重采样的 95% 区间为 96.14–98.30 ms。72 次首 token 均与基线一致。

实验使用 RTX 5070、Qwen2.5-1.5B 和 FP16，单请求共享约 98% 的输入。计时从 GPU 上已有输入到取回首个 token，不含分词、缓存预建、裁剪、排队和网络。主实验另用 8 道补充题核对输出，四档缓存下均与完整预填充一致，每题最多检查 16 个 token 或至结束符。该结果只衡量模型侧热缓存命中的延迟，不能直接外推线上服务。

[后续 Profiler 实验](serving/README.md#attention-dispatch)发现，切换掩码时 Transformers 也会改变传给 SDPA 的 KV 头表示。在 8 道长输入题上保持隐式掩码，仅展开 KV 头，算子就从 math 切换到 efficient attention，首 token 延迟中位数从 232.53 降至 110.92 ms。原先的差值不能单独归因于掩码。

## 量化的取舍

[较早的四组独立测试](https://matt1919.github.io/instrument-llm-lab/?lang=zh&view=quant#results)把主模型从 FP16 压到 NF4。在普通解码下，峰值显存从 **2.91 降到 1.19 GiB**，通过题数从 **22/24 降到 19/24**，吞吐量从 **23.5 降到 17.1 tokens/s**。这批实验逐个进程运行，和上面的交错测试分别比较。

![原四组实验的耗时、显存和结构评分](figures/benchmark.png)

## 本地运行

使用 Python 3.11。在项目根目录执行以下命令即可复核结果并打开回放，无需显卡或模型。

```bash
git clone https://github.com/Matt1919/instrument-llm-lab.git
cd instrument-llm-lab
python verify_archive.py
python experiments/export.py
python prefix/check.py
python serving/check.py
python -m online.check
python serve.py --open
```

想用自己的资料提问，先按 Ctrl+C 关闭回放服务。准备支持 CUDA 的 NVIDIA 显卡，在独立 Python 环境中安装依赖并下载固定版本的两个 Qwen 模型，权重合计约 4.1 GB。

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare_models.py models
python serve.py --models models --open
```

在[本机网页](http://127.0.0.1:8765/)选择案例，修改资料或问题即可提问。服务绑定本机地址，每次处理一个请求。网页下拉框切换历史结果，**实时推理模式由启动命令决定**。

| 在 `python serve.py --models models --open` 后追加 | 本地模式 |
|---|---|
| 不加参数 | 普通 FP16，启动快，适合长一些的资料 |
| `--precision nf4` | 主模型 4 位量化 |
| `--draft` | 原版推测解码，每轮最多猜 4 个 token |
| `--graphs` | 普通 FP16 图回放，建议交互时先试 |
| `--graphs --draft` | V7，每轮猜 1 个 token 并使用图回放 |

图回放需要额外的启动准备时间，提示词和生成内容共享 512 个缓存位置。资料过长时可截短片段或去掉 `--graphs`。英文界面使用英文提示词自由提问。只有归档题目有参考评分。

[解码实现](engine.py) · [评分逻辑](tasks.py) · [草稿变体](experiments/variants.py) · [图回放](experiments/replay.py) · [复现实验](EXPERIMENTS.md) · [MIT 许可](LICENSE)

作者 Andy Wang。Codex 协助实现、测试、文字复核和文档整理。仪器资料由各厂商发布，[1.5B 主模型](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)和 [0.5B 草稿模型](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)由 Qwen 发布。原始 PDF 和模型权重需另行获取。
