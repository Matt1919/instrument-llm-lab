"""GSP original batch kernel benchmark. Only override local directory and output path, set seed."""

from pathlib import Path

import torch
from benchmarks import qwen35_batch_kernel_compare as b

b.ROOT = Path.cwd() / "q35"
b.MODEL = str(Path.cwd() / "qwen35")
assert not (b.ROOT / "results/qwen35-batch-kernel-compare/results.json").exists()
torch.manual_seed(211)
b.main()
