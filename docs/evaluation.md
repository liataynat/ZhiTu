# �̶�����Э���벢������

���������������ս����ʵ��ʹ�õ�15������benchmark����22,964�������У�������MMBench v1.0��OSWorld-G Refined��·���顣��ͬ�����ϴ���ZhiTu��ZhiTu-All��`benchmarks/mvr15/`����16,153��ԭͼ��Լ1.02GB����ʷѵ�����ݹ鵵�Ƿ���ͣ��Ӱ�����ʹ�ñ��������

```bash
zhitu-data --repo liataynat/ZhiTu --revision 4c4e833167ce49be2e6874b9ced8ece307c26696 \
  --benchmarks-only --root /your/data/zhitu-bench
```

���������ر���������˶Է����嵥SHA256�����ȫ��ͼƬ�������ÿ��������ʾ����ͼƬ����������52.8��ѵ���ı���110GBѵ��ͼƬ��`questions.zh.jsonl.gz`�ǿɶ���������ʾ��ֱ�ӽ���ʵ�ʶ���tokenͷ�����ڼ�飻��ʽ����ʹ��`inputs/dataset_zh.jsonl.gz`��`inputs/rawgui_zh.jsonl.gz`�ڵ�`head_token_ids`��ƴ��`<think>\n`�����ٴη��롢�طִʻ�����system��

`inputs/questions.jsonl.gz`����ԭ�ο��𰸡�ԭ���������GUI���ν�ꣻ`protocol.json`��������Э�飻`image_index.jsonl.gz`��¼ÿ��ԭͼ�Ĺ�ϣ����ѡģ�͵��������뱣��ԭʵ������汾��ͼ�����֡�����Ӣ��ѡ��/ָ���ԭ����Compass��ʹ��ԭӢ�Ĳο�������ı������зֿھ���

## �ֿ�����

��ÿ������Ȩ���п�������һ�����̣���`--num-shards 7 --shard-index 0`��6��ÿ������ʹ�ò�ͬ����ļ���ÿ��8��������Ĭ���Դ�ϵ��0.68����ȷ�Ͽռ���������С���Ҫ��ֹ�����û����̡�

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 zhitu-generate \
  --root /your/data/zhitu-bench --model liataynat/ZhiTu --label zhitu --language zh \
  --num-shards 7 --shard-index 0 --output outputs/zhitu.zh.part0.jsonl
```

�������ļ��ɷֱ����֣����`zhitu-report --scores outputs/zhitu.zh.part*.scores.jsonl`���ܡ�����ȫ����Ŀ��࿨��Ƭ��ѭͬһ��ʾ/����/�������ã�������֤��ֵ���㼰������λ��ͬ��

## �����Ӧ

| label | language | model |
|---|---|---|
| base | en | Qwen/Qwen3.5-4B-Base |
| zhitu | en | liataynat/ZhiTu |
| base | zh | Qwen/Qwen3.5-4B-Base |
| zhitu | zh | liataynat/ZhiTu |

����benchmark����ʽ֧�ֱ��е�`zh`���顣`en`�������ѹ鵵��ʷ�ɼ�������Ӣ����Ҫ����׼��Ӣ�Ķ������룬�����������·�������ԭӢ�����ݡ�

Base����ʹ����ͬ�̶�revision��Ȩ��/��������������snapshot_download�̶���`1001bb4d826a52d1f399e183466143f4da7b741b`�󴫱���·����ZhiTu��benchmarkҲ�̶�HF release commit�����ڽ������ò�ͬ�汾��

���մ�ͶӰ�������һ�£�����˼��������`</think>`���������ȡ���һ������`<answer>...</answer>`�����ޱ�ǩ��ʹ��˼��������ķǿ����ݡ�δ����˼����δ�պϴ𰸺Ϳ�����ƴ���GUI��������ʽ(0,0)���ˣ��ܴ�Ŀ�갴(-1,-1)�ж�������/����ΰ�ԭ�ߴ�ӳ�䡣

Compass����ԭӢ�������ԭӢ�Ĳο�����Ϊ�̶��������ݣ����ĺ�ѡ�������ı�����������ɲ�����ζ�Ų�������Ҳ�����롣CoT��������Ҫ���մ��б𡣲����������������������������֤�ݡ�

����MMBench��ÿ���з֣�`cycle_accuracy`��ͬһ�������ֻ��ж��Բ���ͨ��������benchmark������ֶ�ͨ��������һ�¡�����Ҫ��ÿ��ȫ��22,964�м�ΨһID��ȱ��ֱ��ʧ�ܣ������ɲ��ָ��ǵ���ʽ��ֵ��
