# ѵ�������밲װ

ѵ����������`configs/sft.json`��ģ�����̶�ΪQwen/Qwen3.5-4B-Base��`1001bb4d826a52d1f399e183466143f4da7b741b`��ѵ������Ĭ�ϱ������revision��ͬʱ�̶�Ȩ�ء���������ִ�����Դ����Ҫ���õ�ǰmain�汾��ѵ����vLLM����ʹ�ö���������

## ������¼

| ��Ŀ | �汾������ |
|---|---|
| OS / Python | Linux x86_64 / Python 3.12.14 |
| PyTorch / CUDA���� / cuDNN | 2.6.0 / 12.4 / 9.1.0 |
| Transformers / Tokenizers | 5.6.0 / 0.22.2 |
| LLaMA-Factory | ���������в鵽0.9.5��ԭѵ��δ��¼��ȷGit�ύ |
| DeepSpeed / FlashAttention | 0.19.7 / 2.8.3 |
| Liger / Accelerate | 0.8.4 / 1.11.0 |
| Datasets / PyArrow | 4.0.0 / 25.0.1 |
| PEFT / TRL / Safetensors | 0.18.1 / 0.24.0 / 0.8.0 |
| FLA / CausalConv1d | flash-linear-attention 0.5.2 / causal_conv1d 1.7.0 |
| �����뾫�� | 8����ÿ��batch1���ݶ��ۻ�4��ȫ��batch32��BF16��ZeRO-2��FA2��packing |

`metadata/training_environment.json`����ԭѵ����¼�еĺ��İ汾��`metadata/training_environment_observed.json`��`requirements-train-observed.lock.txt`��2026-12-06���Ա�����ѵ������ȡ�õ���������/�汾�嵥����148�����а�������LLaMA-FactoryԴ��ָ�ơ����嵥û��ƾ֤��˽������URL�������·�������ܰѵ��չ۲����Ϊԭѵ��ʱ�̵��������ա�ԭʼLLaMA-Factory Git�ύδ��¼����˰�װͬ�汾������˶�Qwen3.5ģ�弰��������ԡ�

## ��װ˳��

ʹ���µ�Linuxѵ�������������޸Ĺ������������������ǰ�����������¼��֯�İ�װ��ڣ�δ����һ̨�ɾ����������½���ȫ��ѵ����֤��

```bash
conda create -n zhitu-train python=3.12.14 -y
conda activate zhitu-train
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
# ��װ�����Ѽ�¼��ʱ�����汾���������������滻��������Torch/Transformers��
# FA2��DeepSpeed��CausalConv1d��Դ�빹����Ҫ���õ�CUDA toolkit���������빹��������
python -m pip install --no-deps --no-build-isolation -r requirements-train-observed.lock.txt
python -m pip install --no-deps -e .
```

CUDA toolkit���ڱ�����չ��`torch.version.cuda`����Torch wheel��CUDA���������߲�ͬ��ԭ���ʹ��`CUDA_HOME=/usr/local/cuda`����·��Ӧָ��ǰ����ʵ�ʿ��õļ���toolkit��ĳЩ��չ������Ҫ��ԭwheel��Դ�빹�������ܽ�ƾ�汾�嵥��ŵ��ƽ̨��װһ���ɹ���

`--fa-none-guard`���Ѽ�¼��Transformers 5.6.0��ѡattention sink��ֵ�޸���ֻ�����ڵ�ǰѵ�����̣�Դ���`zhitu/runtime_compatibility.py`��ʹ�����޸��������汾ʱ��Ҫֱ�ӻ���������ǿ��ʩ�Ӹ��޸���

## ����ǰ�˶�

����`zhitu-data`�ָ�ȫ��527,809��ѵ��������ԭͼ��Ȼ������һ��ѵ�����ü���ģrevision��32K���ȡ�����CoT���Ӿ����ᡢ2epoch��ȫ��batch32��������ʱ�����ݶ��ۻ��Ա���ȫ��batch32���������ⰴ`docs/evaluation.md`׼���ѷ���������15������benchmark��ʹ��ͬһ������ʾ������Э�顣δ����ѵ������Ӱ���ѷ�������Ȩ��ֱ��ʹ�á�
