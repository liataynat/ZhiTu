# ZhiTu · 知图中文多模态CoT

**ZhiTu-CoT-4B** 基于 Qwen3.5-4B-Base。这个仓库提供与已交付模型对应的训练配置、可移植评测代码和完整 15 项结果。

项目团队以公开英文语料中汇集的多来源图文推理样本为基础，使用自建流水线将问题、答案和已有推理过程译为中文。流水线保留原图与样本 ID，对译文进行格式和完整性检查，并对异常样本进行重试或恢复，最终构建了包含 **527,809 条样本**的中文图文 CoT 训练集，用于 ZhiTu-CoT-4B 的监督微调。 [上游英文语料 · OpenDataArena](https://huggingface.co/datasets/OpenDataArena/MMVistaReason-SFT-528K)

> 2026-12-05 09:12（北京时间），HF主库的527,809条训练文本、449,367张原图及最终权重已完成上传和核验，共112个主要资产文件、约121.71GB。历史数据归档按用户要求暂停；GitHub代码仓库仍为私有。模型使用最终2轮SFT权重，没有RL，没有根据benchmark选择checkpoint。

最终正式结果实际使用的15项中文benchmark现已单独发布：22,964条评测记录、16,153张原图、冻结提示和原评分参考，共约1.02GB。可独立下载，无需取得训练集图片；历史训练数据归档仍保持暂停。

## 交付位置

| 仓库 | 内容 | 状态 |
|---|---|---|
| [HF: liataynat/ZhiTu](https://huggingface.co/liataynat/ZhiTu) | ZhiTu最终权重、527,809条主训练集、449,367张原图、最终15项中文benchmark及训练摘要 | 公开；主资产完整，中文benchmark已发布 |
| [HF: liataynat/ZhiTu-All](https://huggingface.co/liataynat/ZhiTu-All) | 相同ZhiTu权重与完整主数据；另有部分历史归档 | 公开；主资产完成，历史归档暂停且未完整交付 |
| [GitHub: liataynat/ZhiTu](https://github.com/liataynat/ZhiTu) | 本代码、配置、使用说明与评测结果 | 已上传，私有 |

两个HF库均为**模型类型仓库**，使根目录权重可以直接`from_pretrained()`。数据位于`data/`；这种组织不使用HF Dataset Viewer，使用下面的工具下载准备。ZhiTu-All保留版本边界，不将重复/重叠版本拼接成虚增的独立样本数。

## 快速开始

```bash
git clone https://github.com/liataynat/ZhiTu.git
cd ZhiTu
python -m pip install -e .
hf auth login
```

只做推理时，无需下载训练数据：

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

repo = "liataynat/ZhiTu"
processor = AutoProcessor.from_pretrained(repo)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    repo, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
).eval()
messages = [{"role": "user", "content": [
    {"type": "image", "image": "example.png"},
    {"type": "text", "text": "请分析图片并回答问题。"}
]}]
inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
    enable_thinking=True, return_dict=True, return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, do_sample=False, max_new_tokens=16384,
        repetition_penalty=1.05, eos_token_id=[248044, 248046])
print(processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

上例是使用模型的示例，不等同于下文固定benchmark提示词；正式评测使用已冻结的token前缀，避免图像标记后换行和聊天模板漂移。

## 数据准备

```bash
zhitu-data --repo liataynat/ZhiTu --revision c01a3af1fc382b90aa0f29ced79bce6bc6e49f60 \
  --root /your/data/zhitu --prepare-training /your/data/zhitu-prepared
```

`data/zh528k/train.jsonl.gz`保存原ID、`messages`、图片引用、参考答案、teacher tier、来源Parquet定位及内容哈希；用户问题作为输入，assistant完整CoT和最终答案作为监督目标。训练集全部527,809条，没有从中再划验证或测试集。15项benchmark是另外的测试资源。

图片采用发布清单声明的方式：若提供`images/shards/*.tar`，工具安全解包并保留原图字节；若采用公开源恢复模式，先按`docs/data.md`恢复原图。不能把只有文本的下载目录误当成已经可训练的完整多模态数据。`zhitu-data`会验证训练行的图片实际存在，不会跳过缺图行。

## SFT训练

训练与vLLM评测使用**独立环境**。安装顺序、Python/CUDA版本及完整包清单见[训练环境说明](docs/training_environment.md)。`metadata/training_environment.json`是原核心记录，`requirements-train-observed.lock.txt`与`metadata/training_environment_observed.json`保存2026-12-06保留环境中的148个包版本及LLaMA-Factory源码指纹。原运行没有记录LLaMA-Factory精确Git提交，已区分原记录和后续观察；不承诺跨环境逐位相同。

| 配置 | 记录值 |
|---|---|
| 初始模型 | Qwen/Qwen3.5-4B-Base；从官方Base初始化 |
| 训练目标 | 完整中文CoT及最终答案；不对user prompt计算损失 |
| 数据 / 轮数 | 527,809条 / 2 epochs |
| 学习率 / 调度 | 1e-5 / cosine；warmup 0.1 |
| 序列长度 | 32,768；为保留完整中文CoT |
| batch | 每卡1 × 8卡 × 累积4 = 全局32 |
| 精度与并行 | BF16、DeepSpeed ZeRO-2、FA2、Liger、gradient checkpointing、packing |
| 训练组件 | 视觉塔与projector冻结；语言模型参数全部SFT |
| 完成状态 | 2,542步；最终2 epochs权重，无benchmark选权重 |
| 监督覆盖 | 每epoch 1,038,946,452个监督token，打包后完整保留 |

```bash
# 只选择你已获授权且空闲的卡；脚本不会自动抢占或停止任何服务。
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc_per_node=8 -m zhitu.train \
  --data-dir /your/data/zhitu-prepared --output-dir /your/runs/ZhiTu \
  --cache-dir /your/cache/zhitu-32k --world-size 8 --gradient-accumulation 4 \
  --fa-none-guard
```

`--fa-none-guard`仅用于已记录的Transformers 5.6.0可选attention sink空值问题；它只修改当前进程中的函数，不写共享安装目录。使用已修复版本时不要传该参数。默认从Base重新开始，恢复训练必须显式传`--resume /your/checkpoint`。4卡时可用`--world-size 4 --gradient-accumulation 8`保留全局batch32；7卡无法用相同整数配置精确达到32，不能直接冒充同一训练配置。

## 15项中英文评测

完整步骤见[评测说明](docs/evaluation.md)。本次发布的是最后正式结果表实际使用的15项中文benchmark，题目、原图、冻结token头、金标和原评分协议均保留。可单独下载约1.02GB评测包：

```bash
zhitu-data --repo liataynat/ZhiTu --revision 4c4e833167ce49be2e6874b9ced8ece307c26696 \
  --benchmarks-only --root /your/data/zhitu-bench
```

该命令检查所有文件SHA256，解包原图，并核验22,964条提示与16,153张图的覆盖。评分仍使用原英文参考与问题；这不把金标放进待测模型输入。下面的`--root`指向刚准备好的评测目录。四组历史结果是**英文Base、英文ZhiTu、中文Base、中文ZhiTu**；本次新增发布的候选输入仅为中文两组，英文历史结果仍保留作参考。

```bash
# 在独立的vLLM 0.19.0环境运行；这里仅举一组，其他组更换label/language/model。
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 \
zhitu-generate --root /your/data/zhitu-bench --model liataynat/ZhiTu \
  --label zhitu --language zh --output outputs/zhitu.zh.jsonl

CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 \
zhitu-score --root /your/data/zhitu-bench --predictions outputs/zhitu.zh.jsonl \
  --output outputs/zhitu.zh.scores.jsonl --judge OpenDataArena/CompassVerifier-7B

zhitu-report --root /your/data/zhitu-bench --scores outputs/zhitu.zh.scores.jsonl \
  --output outputs/zhitu.zh.report.json
```

- 候选输出上限16,384 token，temperature=0、top_p=1、top_k=-1、rep=1.05、seed=42；开放`<think>\n`，不额外添加system。
- 输入使用已冻结的原生提示token头及原图顺序。OSWorld-G为**Original＋开放思考＋原生提示**，不混入Refined附加说明试验。
- OSWorld-G使用0–1000归一化坐标的原区域几何判定，不使用Compass。其余14项使用官方CV_PROMPT比较**投影后的最终答案**，忽略CoT语义；A正确，B/C和无有效最终答案计错。
- Compass生成预算2,048 token，上下文32,768；遇到上下文溢出直接报错，不静默截断。候选的16K限制与裁判的2K限制是两件事。
- MMBench V1.1主表逐行准确率，全轮换通过率为另列诊断，不混用。MathVista与MathVerse均为mini版本。
- 每组主结果22,964行；全覆盖后才生成15项均值。触顶和无效输出保留在分母；均值按benchmark等权。
- 固定seed与greedy不保证换硬件/批次后逐字一致；本发布入口保持提示与评分协议，记录的历史分数不是新运行的保证值。

## 已记录结果

| Benchmark | 英文Base | 英文ZhiTu（Δpp） | 中文Base | 中文ZhiTu（Δpp） |
|---|---:|---:|---:|---:|
| OSWorld-G Original | 30.14 | 51.06 (+20.92) | 30.14 | 48.76 (+18.62) |
| CV-Bench-2D | 81.36 | 80.11 (-1.25) | 79.90 | 78.86 (-1.04) |
| CV-Bench-3D | 91.25 | 90.58 (-0.67) | 89.33 | 87.75 (-1.58) |
| MMBench V1.1 | 90.09 | 88.95 (-1.15) | 89.87 | 89.34 (-0.53) |
| RealWorldQA | 73.07 | 72.94 (-0.13) | 71.50 | 71.90 (+0.39) |
| CountBenchQA | 88.09 | 87.47 (-0.62) | 86.65 | 86.86 (+0.21) |
| SFE | 14.34 | 17.11 (+2.77) | 15.06 | 18.80 (+3.73) |
| MMMU val | 61.89 | 67.78 (+5.89) | 63.56 | 65.56 (+2.00) |
| ScienceQA | 93.46 | 94.10 (+0.64) | 92.61 | 94.74 (+2.13) |
| MathVista mini | 77.90 | 79.80 (+1.90) | 73.50 | 79.60 (+6.10) |
| MathVerse mini | 66.90 | 76.35 (+9.44) | 68.35 | 76.27 (+7.92) |
| LogicVista | 57.72 | 61.97 (+4.25) | 59.06 | 60.18 (+1.12) |
| VisuLogic | 13.70 | 26.80 (+13.10) | 14.40 | 25.70 (+11.30) |
| ChartQA | 83.44 | 83.68 (+0.24) | 82.68 | 83.52 (+0.84) |
| CharXiv reasoning | 61.30 | 63.90 (+2.60) | 57.30 | 64.50 (+7.20) |
| 现实场景6项均值 | 75.67 | 78.52 (+2.85) | 74.57 | 77.24 (+2.68) |
| 分析型9项均值 | 58.96 | 63.50 (+4.54) | 58.50 | 63.21 (+4.70) |
| 全部15项均值 | 65.64 | 69.51 (+3.86) | 64.93 | 68.82 (+3.89) |

中文15项均值64.93→68.82，绝对提高3.89个百分点，相对提高约6.00%。完整精度JSON/CSV见[results](results/)。数据中有重叠版本，不能把ZhiTu-All各版本行数相加当作独立数据总量。

## 来源、边界与发布核验

本代码整理后已通过6项CPU协议检查：`python -m unittest discover -s tests -v`。这些检查覆盖最终答案提取、GUI坐标几何、Compass判决解析、路径边界和完整评测分母。整理后的可移植入口尚未重新启动GPU训练或全量评测；表中分数来自已完成的历史实验，不能把CPU检查当作新GPU复现实验。

来源及许可见[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本项目提供中文化、数据整理、训练及协议核对成果，不隐去上游数据与方法来源。图片与原始题目按各来源条款使用。

每个HF包应包含`metadata/release_manifest.json`，记录数据行数、文件SHA256、权重身份与图片交付模式。ZhiTu权重SHA256为`24e6f022dd4973b59ae80b01e993a23a10fb0b6be1aacafe281983a011c4c020`，重命名不改变权重。发布状态以该清单和实际远端文件为准；仓库创建或README上传不等于大文件已经全部上传。
