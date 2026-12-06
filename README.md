# ZhiTu �� ֪ͼ���Ķ�ģ̬CoT

**ZhiTu-CoT-4B**����Qwen3.5-4B-Base����527,809������ͼ�����������Ͻ��мල΢��������ֿ��ṩ���ѽ���ģ�Ͷ�Ӧ��ѵ�����á�����ֲ������������15������

> 2026-12-05 09:12������ʱ�䣩��HF�����527,809��ѵ���ı���449,367��ԭͼ������Ȩ��������ϴ��ͺ��飬��112����Ҫ�ʲ��ļ���Լ121.71GB����ʷ���ݹ鵵���û�Ҫ����ͣ��GitHub����ֿ���Ϊ˽�С�ģ��ʹ������2��SFTȨ�أ�û��RL��û�и���benchmarkѡ��checkpoint��

������ʽ���ʵ��ʹ�õ�15������benchmark���ѵ���������22,964�������¼��16,153��ԭͼ��������ʾ��ԭ���ֲο�����Լ1.02GB���ɶ������أ�����ȡ��ѵ����ͼƬ����ʷѵ�����ݹ鵵�Ա�����ͣ��

## ����λ��

| �ֿ� | ���� | ״̬ |
|---|---|---|
| [HF: liataynat/ZhiTu](https://huggingface.co/liataynat/ZhiTu) | ZhiTu����Ȩ�ء�527,809����ѵ������449,367��ԭͼ������15������benchmark��ѵ��ժҪ | ���������ʲ�����������benchmark�ѷ��� |
| [HF: liataynat/ZhiTu-All](https://huggingface.co/liataynat/ZhiTu-All) | ��ͬZhiTuȨ�������������ݣ����в�����ʷ�鵵 | ���������ʲ���ɣ���ʷ�鵵��ͣ��δ�������� |
| [GitHub: liataynat/ZhiTu](https://github.com/liataynat/ZhiTu) | �����롢���á�ʹ��˵���������� | ���ϴ���˽�� |

����HF���Ϊ**ģ�����Ͳֿ�**��ʹ��Ŀ¼Ȩ�ؿ���ֱ��`from_pretrained()`������λ��`data/`��������֯��ʹ��HF Dataset Viewer��ʹ������Ĺ�������׼����ZhiTu-All�����汾�߽磬�����ظ�/�ص��汾ƴ�ӳ������Ķ�����������

## ���ٿ�ʼ

```bash
git clone https://github.com/liataynat/ZhiTu.git
cd ZhiTu
python -m pip install -e .
hf auth login
```

ֻ������ʱ����������ѵ�����ݣ�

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
    {"type": "text", "text": "�����ͼƬ���ش����⡣"}
]}]
inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
    enable_thinking=True, return_dict=True, return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, do_sample=False, max_new_tokens=16384,
        repetition_penalty=1.05, eos_token_id=[248044, 248046])
print(processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

������ʹ��ģ�͵�ʾ��������ͬ�����Ĺ̶�benchmark��ʾ�ʣ���ʽ����ʹ���Ѷ����tokenǰ׺������ͼ���Ǻ��к�����ģ��Ư�ơ�

## ����׼��

```bash
zhitu-data --repo liataynat/ZhiTu --revision c01a3af1fc382b90aa0f29ced79bce6bc6e49f60 \
  --root /your/data/zhitu --prepare-training /your/data/zhitu-prepared
```

`data/zh528k/train.jsonl.gz`����ԭID��`messages`��ͼƬ���á��ο��𰸡�teacher tier����ԴParquet��λ�����ݹ�ϣ���û�������Ϊ���룬assistant����CoT�����մ���Ϊ�ලĿ�ꡣѵ����ȫ��527,809����û�д����ٻ���֤����Լ���15��benchmark������Ĳ�����Դ��

ͼƬ���÷����嵥�����ķ�ʽ�����ṩ`images/shards/*.tar`�����߰�ȫ���������ԭͼ�ֽڣ������ù���Դ�ָ�ģʽ���Ȱ�`docs/data.md`�ָ�ԭͼ�����ܰ�ֻ���ı�������Ŀ¼�󵱳��Ѿ���ѵ����������ģ̬���ݡ�`zhitu-data`����֤ѵ���е�ͼƬʵ�ʴ��ڣ���������ȱͼ�С�

## SFTѵ��

ѵ����vLLM����ʹ��**��������**����װ˳��Python/CUDA�汾���������嵥��[ѵ������˵��](docs/training_environment.md)��`metadata/training_environment.json`��ԭ���ļ�¼��`requirements-train-observed.lock.txt`��`metadata/training_environment_observed.json`����2026-12-06���������е�148�����汾��LLaMA-FactoryԴ��ָ�ơ�ԭ����û�м�¼LLaMA-Factory��ȷGit�ύ��������ԭ��¼�ͺ����۲죻����ŵ�绷����λ��ͬ��

| ���� | ��¼ֵ |
|---|---|
| ��ʼģ�� | Qwen/Qwen3.5-4B-Base���ӹٷ�Base��ʼ�� |
| ѵ��Ŀ�� | ��������CoT�����մ𰸣�����user prompt������ʧ |
| ���� / ���� | 527,809�� / 2 epochs |
| ѧϰ�� / ���� | 1e-5 / cosine��warmup 0.1 |
| ���г��� | 32,768��Ϊ������������CoT |
| batch | ÿ��1 �� 8�� �� �ۻ�4 = ȫ��32 |
| �����벢�� | BF16��DeepSpeed ZeRO-2��FA2��Liger��gradient checkpointing��packing |
| ѵ����� | �Ӿ�����projector���᣻����ģ�Ͳ���ȫ��SFT |
| ���״̬ | 2,542��������2 epochsȨ�أ���benchmarkѡȨ�� |
| �ල���� | ÿepoch 1,038,946,452���ලtoken��������������� |

```bash
# ֻѡ�����ѻ���Ȩ�ҿ��еĿ����ű������Զ���ռ��ֹͣ�κη���
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc_per_node=8 -m zhitu.train \
  --data-dir /your/data/zhitu-prepared --output-dir /your/runs/ZhiTu \
  --cache-dir /your/cache/zhitu-32k --world-size 8 --gradient-accumulation 4 \
  --fa-none-guard
```

`--fa-none-guard`�������Ѽ�¼��Transformers 5.6.0��ѡattention sink��ֵ���⣻��ֻ�޸ĵ�ǰ�����еĺ�������д������װĿ¼��ʹ�����޸��汾ʱ��Ҫ���ò�����Ĭ�ϴ�Base���¿�ʼ���ָ�ѵ��������ʽ��`--resume /your/checkpoint`��4��ʱ����`--world-size 4 --gradient-accumulation 8`����ȫ��batch32��7���޷�����ͬ�������þ�ȷ�ﵽ32������ֱ��ð��ͬһѵ�����á�

## 15����Ӣ������

���������[����˵��](docs/evaluation.md)�����η������������ʽ�����ʵ��ʹ�õ�15������benchmark����Ŀ��ԭͼ������tokenͷ������ԭ����Э����������ɵ�������Լ1.02GB�������

```bash
zhitu-data --repo liataynat/ZhiTu --revision 4c4e833167ce49be2e6874b9ced8ece307c26696 \
  --benchmarks-only --root /your/data/zhitu-bench
```

�������������ļ�SHA256�����ԭͼ��������22,964����ʾ��16,153��ͼ�ĸ��ǡ�������ʹ��ԭӢ�Ĳο������⣻�ⲻ�ѽ��Ž�����ģ�����롣�����`--root`ָ���׼���õ�����Ŀ¼��������ʷ�����**Ӣ��Base��Ӣ��ZhiTu������Base������ZhiTu**���������������ĺ�ѡ�����Ϊ�������飬Ӣ����ʷ����Ա������ο���

```bash
# �ڶ�����vLLM 0.19.0�������У��������һ�飬���������label/language/model��
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 \
zhitu-generate --root /your/data/zhitu-bench --model liataynat/ZhiTu \
  --label zhitu --language zh --output outputs/zhitu.zh.jsonl

CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 \
zhitu-score --root /your/data/zhitu-bench --predictions outputs/zhitu.zh.jsonl \
  --output outputs/zhitu.zh.scores.jsonl --judge OpenDataArena/CompassVerifier-7B

zhitu-report --root /your/data/zhitu-bench --scores outputs/zhitu.zh.scores.jsonl \
  --output outputs/zhitu.zh.report.json
```

- ��ѡ�������16,384 token��temperature=0��top_p=1��top_k=-1��rep=1.05��seed=42������`<think>\n`������������system��
- ����ʹ���Ѷ����ԭ����ʾtokenͷ��ԭͼ˳��OSWorld-GΪ**Original������˼����ԭ����ʾ**��������Refined����˵�����顣
- OSWorld-Gʹ��0�C1000��һ�������ԭ���򼸺��ж�����ʹ��Compass������14��ʹ�ùٷ�CV_PROMPT�Ƚ�**ͶӰ������մ�**������CoT���壻A��ȷ��B/C������Ч���մ𰸼ƴ���
- Compass����Ԥ��2,048 token��������32,768���������������ֱ�ӱ���������Ĭ�ضϡ���ѡ��16K��������е�2K�����������¡�
- MMBench V1.1��������׼ȷ�ʣ�ȫ�ֻ�ͨ����Ϊ������ϣ������á�MathVista��MathVerse��Ϊmini�汾��
- ÿ�������22,964�У�ȫ���Ǻ������15���ֵ����������Ч��������ڷ�ĸ����ֵ��benchmark��Ȩ��
- �̶�seed��greedy����֤��Ӳ��/���κ�����һ�£���������ڱ�����ʾ������Э�飬��¼����ʷ�������������еı�ֵ֤��

## �Ѽ�¼���

| Benchmark | Ӣ��Base | Ӣ��ZhiTu����pp�� | ����Base | ����ZhiTu����pp�� |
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
| ��ʵ����6���ֵ | 75.67 | 78.52 (+2.85) | 74.57 | 77.24 (+2.68) |
| ������9���ֵ | 58.96 | 63.50 (+4.54) | 58.50 | 63.21 (+4.70) |
| ȫ��15���ֵ | 65.64 | 69.51 (+3.86) | 64.93 | 68.82 (+3.89) |

����15���ֵ64.93��68.82���������3.89���ٷֵ㣬������Լ6.00%����������JSON/CSV��[results](results/)�����������ص��汾�����ܰ�ZhiTu-All���汾������ӵ�����������������

## ��Դ���߽��뷢������

��������������ͨ��6��CPUЭ���飺`python -m unittest discover -s tests -v`����Щ��鸲�����մ���ȡ��GUI���꼸�Ρ�Compass�о�������·���߽�����������ĸ��������Ŀ���ֲ�����δ��������GPUѵ����ȫ�����⣻���з�����������ɵ���ʷʵ�飬���ܰ�CPU��鵱����GPU����ʵ�顣

��Դ�����ɼ�[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)������Ŀ�ṩ���Ļ�������������ѵ����Э��˶Գɹ�������ȥ���������뷽����Դ��ͼƬ��ԭʼ��Ŀ������Դ����ʹ�á�

ÿ��HF��Ӧ����`metadata/release_manifest.json`����¼�����������ļ�SHA256��Ȩ��������ͼƬ����ģʽ��ZhiTuȨ��SHA256Ϊ`24e6f022dd4973b59ae80b01e993a23a10fb0b6be1aacafe281983a011c4c020`�����������ı�Ȩ�ء�����״̬�Ը��嵥��ʵ��Զ���ļ�Ϊ׼���ֿⴴ����README�ϴ������ڴ��ļ��Ѿ�ȫ���ϴ���
