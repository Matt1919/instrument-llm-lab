# Phase 1 · 复现说明

结果与源码快照分开存放。独立运行前请使用全新输出目录，勿覆盖本轮测量。数据包不含权重、第三方运行库、缓存或用户账户信息。

## 来源和环境

- [GSP v0.1.1](https://github.com/StealthEyeLLC/grammar-sparse-projection/tree/840d17ad198c61b6f4da4c6f9c57ffccbce21e9a) 检出为 gsp，提交 840d17ad198c61b6f4da4c6f9c57ffccbce21e9a。注意 gsp/results 内都是上游数据。
- [Instrument LLM Lab](https://github.com/Matt1919/instrument-llm-lab/tree/1fddcc6d933b5e470af01946262721efb6aee612) 检出到独立目录，设置 ILAB 为该路径。原始题目与请求位于 data/cases.jsonl、online/http.jsonl。
- [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) 固定版本 15852e8c16360a2fea060d615a32b45270f8a8fc，保存到 qwen35。公开模型清单见 qwen35/manifest.json。
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) 固定版本 989aa7980e4cf806f80c7fef2b1adb7bc71aa306。设置 GSP_MODEL 为本地模型目录。原项目加载器对权重、模板与分词器做摘要核对。
- GSP 栈用 Python 3.12.14、torch 2.11.0+cu130、transformers 5.7.0、xgrammar 0.2.9、triton-windows 3.6.0.post26、tokenizers 0.22.2。原引擎栈使用 Python 3.11.15、torch 2.11.0+cu128、transformers 4.55.4 和原项目依赖。两套环境各自在内部比较，不直接相减。单卡串行运行，启用 HF_HUB_OFFLINE。参考原机的 GPU 型号和包版本与这里不同。

## 执行次序

1. 在 GSP 环境将 PYTHONPATH 指向 gsp 根目录。依次运行 gsp/tests 下 test_triton_sparse.py、test_triton_block_gemm.py、test_adaptive_dispatch.py，标准输出保存成同名 .log。测试 XGrammar 掩码、贪心 token 与分派路径。
2. 同一环境依次执行 python pair.py q25 和 python pair.py q35。驱动只改变模型与输出目录，并在每种任务开始前采集硬件状态。保留原作者的预热、四个固定样例、30 对 AB/BA 以及跳过首步的计时。程序为两个目录都使用上游默认的 qwen35-adaptive-paired 子目录名，实际模型由父目录标识。python stats.py 用 10,000 次成对比值的中位数 bootstrap 计算区间，随机种子 20260928。固定样例多次重复的区间只描述这台机器当时的计时波动。
3. 在原项目环境将 PYTHONPATH 指向 ILAB 以及对应依赖目录，运行 python profile_lab.py profile http。前一项跑未插桩的阶段计时和分离的 PyTorch Profiler，后一项只使用 127.0.0.1 临时端口、现有在线任务与指定种子。skip128 是仅用于诊断的调度器副本，若整批均为未完成的提示分块，跳过不会产生有效结果的词表投影、argmax 和主机回读。原引擎源码保持不变。
4. 回到 GSP 环境，运行 python mix.py 与 python upstream_batch.py。前者保留 36 条独立输入记录与判定依据，基于 12 组条件的正、负、缺失变体。只测静态输出语法，无命令下发。捕获真实模型在生成判定标签时的隐藏向量，人工将 0 至 4 行掩码改成全开放，控制请求异质性。比较输出投影、掩码、贪心选择及分拆合并，索引、掩码和路由特征在计时前准备，是偏向分拆策略的乐观测试。每场景 45 轮，轮内各方案随机顺序，每次取连续 5 步的均值。后者是上游原批量测试，真实权重和合成隐藏向量，设置随机种子 211。
5. 在原项目环境中执行 python pad.py。5 组各选 1 个长请求和 3 个短请求，每组以相反顺序重复两次，对比所有请求已就绪时一起预填充与先短后长两次预填充。分组后的解码仍然合并。最后在不同输入形状的首次解码步对 repeat_kv、SDPA 与缓存单独标记两轮。此步骤是分析已有热点的补充诊断。
6. 执行 python summarize.py 生成 summary.json。运行 python verify.py --sources 对照本地模型、源文件、参考输出和正式实验结果。算子活动时间只反映跟踪到的 GPU 事件，不能换算成去掉某段代码后可获得的端到端加速。

## 仅离线复核现有数字

进入 diagnostics 目录。使用普通 Python 3.11 或以上版本按顺序运行 python stats.py、python summarize.py、python verify.py 即可。无需模型、联网或 GPU。该流程重新生成两个统计文件，并核对原始样本和输出内部一致性。带 --sources 的额外校验才需要原仓库和模型，本机执行结果保留在 audit.log。模型路径已替换为公开模型名。一次提前终止的试跑未计入结果。
