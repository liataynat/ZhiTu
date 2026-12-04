# 固定评测协议与并发运行

主结果是15项，不包含作为旁路对照的MMBench v1.0和OSWorld-G Refined。输入资源位于ZhiTu-All的`benchmarks/mvr15/inputs/`，包括原始问题/答案、英文与中文token头以及冻结协议。生成代码直接拼接已归档`head_token_ids`与`<think>\n`，不重新翻译题目，不让调用端额外添加system或格式指令。

## 分卡并行

在每张已授权空闲卡上启动一个进程，传`--num-shards 7 --shard-index 0`至6，每个进程使用不同输出文件。每卡8条并发，默认显存系数0.68；先确认空间充足再运行。不要终止其他用户进程。

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 zhitu-generate \
  --root /your/data/zhitu-all --model liataynat/ZhiTu --label zhitu --language zh \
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

Base必须使用相同固定revision的权重/处理器，建议先snapshot_download固定至`1001bb4d826a52d1f399e183466143f4da7b741b`后传本地路径。ZhiTu和benchmark也固定HF release commit，勿在结果间混用不同版本。

最终答案投影与旧评测一致：开放思考必须有`</think>`；随后优先取最后一个完整`<answer>...</answer>`，若无标签则使用思考结束后的非空内容。未结束思考、未闭合答案和空输出计错。GUI解析无隐式(0,0)回退，拒答目标按(-1,-1)判定，矩形/多边形按原尺寸映射。

Compass采用原英文问题和原英文参考答案作为固定裁判依据，中文候选可以中文表达；因此中文题干并不意味着裁判问题也被翻译。CoT不送入主要最终答案判别。裁判输出不是完整推理过程质量的证据。

主表MMBench按每行判分；`cycle_accuracy`是同一题所有轮换行都对才算通过。其他benchmark该诊断字段通常与逐行一致。汇总要求每组全部22,964行及唯一ID；缺行直接失败，不生成部分覆盖的正式均值。
