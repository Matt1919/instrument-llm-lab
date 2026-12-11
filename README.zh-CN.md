# 精密仪器手册上的小模型推理

在一张 RTX 5070 上查仪器手册，让小模型先起草，能省多少时间？FP16 主模型接受了 72.6% 的草稿 token，但完整请求的输出速度从每秒 23.5 个降到了 18.5 个。因此本机演示默认使用 FP16 普通解码。

[打开互动演示](https://matt1919.github.io/instrument-llm-lab/) · [English README](README.md)

![四种配置的实测耗时、显存及结构评分](figures/benchmark.png)

冻结测试有 24 道题，每题提供是德、日置或罗德与施瓦茨手册中的相关资料片段。FP16 有 **22 道**通过结构评分。4-bit NF4 把普通解码的峰值显存从 **2.91 GiB 降到 1.19 GiB**，通过 **19 道**。其中一题要求查 HMC8012 的 2 A 档，FP16 读对了频率上限 **5 kHz**，NF4 却取了相邻档的 **10 kHz**。[查看这道错题](https://matt1919.github.io/instrument-llm-lab/?case=R11&mode=nf4-solo)

还有一种错误，光看数字字段会漏掉。运行时长那道题里，NF4 填对了四个数字，却在中文说明里把“天、时、分、秒”写成了“时、分、秒、毫秒”。演示里可以分别查看字段得分和 10 道记录修订题的文字复核。[查看原始回答与复核](https://matt1919.github.io/instrument-llm-lab/?case=T03&mode=nf4-solo)

## 本机运行

在线演示可以切换题目和配置，回放显卡实测的原始回答。要粘贴自己的资料、现场提问，可在配有 CUDA 显卡的机器上启动。实测使用 Python 3.11。

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare_models.py models
python serve.py --models models --precision fp16 --open
```

两个权重文件合计约 4.1 GB。需要省显存时可改用 `--precision nf4`。加上 `--draft` 可启用推测解码。仅复核已有成绩可直接运行 `python verify_archive.py`，无需加载模型。

[推测解码器](engine.py) 实现了逐块验证和缓存回退。两种精度合计 144 对请求，普通与推测解码的输出 token 和停止状态全部一致。部署使用 bitsandbytes 的 NF4 实现，另写的[参考打包器](quant_audit.py)在三个抽查的权重切片上与其逐字节一致。

[资料出处与评分规则](data/README.md) · [完整实验方法](EXPERIMENTS.md) · [原始运行记录](results/runs/)

项目使用 Codex 辅助实现、调试和整理文档。
