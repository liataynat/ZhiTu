# 训练环境与安装

训练超参数见`configs/sft.json`，模型起点固定为Qwen/Qwen3.5-4B-Base的`1001bb4d826a52d1f399e183466143f4da7b741b`。训练命令默认保留这个revision，同时固定权重、处理器与分词器来源；不要混用当前main版本。训练和vLLM评测使用独立环境。

## 环境记录

| 项目 | 版本或配置 |
|---|---|
| OS / Python | Linux x86_64 / Python 3.12.14 |
| PyTorch / CUDA构建 / cuDNN | 2.6.0 / 12.4 / 9.1.0 |
| Transformers / Tokenizers | 5.6.0 / 0.22.2 |
| LLaMA-Factory | 保留环境中查到0.9.5；原训练未记录精确Git提交 |
| DeepSpeed / FlashAttention | 0.19.7 / 2.8.3 |
| Liger / Accelerate | 0.8.4 / 1.11.0 |
| Datasets / PyArrow | 4.0.0 / 25.0.1 |
| PEFT / TRL / Safetensors | 0.18.1 / 0.24.0 / 0.8.0 |
| FLA / CausalConv1d | flash-linear-attention 0.5.2 / causal_conv1d 1.7.0 |
| 并行与精度 | 8卡、每卡batch1、梯度累积4、全局batch32；BF16、ZeRO-2、FA2、packing |

`metadata/training_environment.json`保留原训练记录中的核心版本。`metadata/training_environment_observed.json`及`requirements-train-observed.lock.txt`是2026-12-06从仍保留的训练环境取得的完整包名/版本清单，含148个发行包及当日LLaMA-Factory源码指纹。该清单没有凭证、私有下载URL或服务器路径；不能把当日观察误称为原训练时刻的完整快照。原始LLaMA-Factory Git提交未记录，因此安装同版本后仍需核对Qwen3.5模板及代码兼容性。

## 安装顺序

使用新的Linux训练环境，避免修改共享环境。以下命令是按保留环境记录组织的安装入口，未在另一台干净机器上重新进行全量训练验证。

```bash
conda create -n zhitu-train python=3.12.14 -y
conda activate zhitu-train
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
# 安装其余已记录包时保留版本，避免依赖解析替换已锁定的Torch/Transformers。
# FA2、DeepSpeed、CausalConv1d等源码构建需要可用的CUDA toolkit、编译器与构建依赖。
python -m pip install --no-deps --no-build-isolation -r requirements-train-observed.lock.txt
python -m pip install --no-deps -e .
```

CUDA toolkit用于编译扩展，`torch.version.cuda`描述Torch wheel的CUDA构建，两者不同。原入口使用`CUDA_HOME=/usr/local/cuda`，此路径应指向当前机器实际可用的兼容toolkit。某些扩展可能需要其原wheel或源码构建，不能仅凭版本清单承诺跨平台安装一定成功。

`--fa-none-guard`是已记录的Transformers 5.6.0可选attention sink空值修复，只作用于当前训练进程；源码见`zhitu/runtime_compatibility.py`。使用已修复的其他版本时不要直接混用依赖或强行施加该修复。

## 启动前核对

先用`zhitu-data`恢复全部527,809条训练数据与原图，然后生成一次训练配置检查基模revision、32K长度、完整CoT、视觉冻结、2epoch及全局batch32。换卡数时调整梯度累积以保持全局batch32。评测另外按`docs/evaluation.md`准备已发布的最终15项中文benchmark，使用同一冻结提示和评分协议。未重新训练并不影响已发布最终权重直接使用。
