# 固定评测协议与并发运行

本发布包就是最终结果表实际使用的15项中文benchmark，共22,964条评分行；不包含MMBench v1.0和OSWorld-G Refined旁路试验。两个 HF 仓库均已发布这套评测数据，见[中文评测目录](https://huggingface.co/liataynat/ZhiTu/tree/main/benchmarks/mvr15)，共16,153张原图、约1.02GB。历史训练数据归档是否暂停不影响独立使用本评测包。

```bash
zhitu-data --repo liataynat/ZhiTu --revision 4c4e833167ce49be2e6874b9ced8ece307c26696 \
  --benchmarks-only --root /your/data/zhitu-bench
```

该命令下载本评测包、核对发布清单SHA256、解包全部图片，并检查每条冻结提示都有图片；不会下载52.8万训练文本或110GB训练图片。`questions.zh.jsonl.gz`是可读版中文提示，直接解码实际冻结token头，便于检查；正式评测使用`inputs/dataset_zh.jsonl.gz`和`inputs/rawgui_zh.jsonl.gz`内的`head_token_ids`，拼接`<think>\n`，不再次翻译、重分词或增加system。

`inputs/questions.jsonl.gz`保存原参考答案、原裁判问题和GUI几何金标；`protocol.json`保存评测协议；`image_index.jsonl.gz`记录每张原图的哈希。候选模型的中文输入保持原实际评测版本，图像文字、部分英文选项/指令保留原样。Compass仍使用原英文参考，避免改变已有判分口径。

## 分卡并行

在每张已授权空闲卡上启动一个进程，传`--num-shards 7 --shard-index 0`至6，每个进程使用不同输出文件。每卡8条并发，默认显存系数0.68；先确认空间充足再运行。不要终止其他用户进程。

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 zhitu-generate \
  --root /your/data/zhitu-bench --model liataynat/ZhiTu --label zhitu --language zh \
  --num-shards 7 --shard-index 0 --output outputs/zhitu.zh.part0.jsonl
```

各生成文件可分别评分；最后`zhitu-report --scores outputs/zhitu.zh.part*.scores.jsonl`汇总。单卡全部题目与多卡分片遵循同一提示/采样/评分设置，但不保证数值计算及调度逐位相同。

## 四组对应

| label | language | model |
|---|---|---|
| base | en | Qwen/Qwen3.5-4B-Base |
| zhitu | en | liataynat/ZhiTu |
| base | zh | Qwen/Qwen3.5-4B-Base |
| zhitu | zh | liataynat/ZhiTu |

本次benchmark包正式支持表中的`zh`两组。`en`两组是已归档历史成绩；重跑英文需要另行准备英文冻结输入，不将中文重新翻译后替代原英文数据。

Base必须使用相同固定revision的权重/处理器，建议先snapshot_download固定至`1001bb4d826a52d1f399e183466143f4da7b741b`后传本地路径。ZhiTu和benchmark也固定HF release commit，勿在结果间混用不同版本。

最终答案投影与旧评测一致：开放思考必须有`</think>`；随后优先取最后一个完整`<answer>...</answer>`，若无标签则使用思考结束后的非空内容。未结束思考、未闭合答案和空输出计错。GUI解析无隐式(0,0)回退，拒答目标按(-1,-1)判定，矩形/多边形按原尺寸映射。

Compass采用原英文问题和原英文参考答案作为固定裁判依据，中文候选可以中文表达；因此中文题干并不意味着裁判问题也被翻译。CoT不送入主要最终答案判别。裁判输出不是完整推理过程质量的证据。

主表MMBench按每行判分；`cycle_accuracy`是同一题所有轮换行都对才算通过。其他benchmark该诊断字段通常与逐行一致。汇总要求每组全部22,964行及唯一ID；缺行直接失败，不生成部分覆盖的正式均值。
