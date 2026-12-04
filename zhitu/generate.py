"""Generate from frozen prompt token heads; preserve image order and open-think prefix."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
from .io import rows, resolve_image, write_json
from .protocol import ORDER, GENERATION, IMAGE_PROCESSING


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--label', choices=['base', 'zhitu'], required=True)
    parser.add_argument('--language', choices=['en', 'zh'], required=True)
    parser.add_argument('--root', type=Path, required=True, help='Extracted ZhiTu-All data root.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--memory-utilization', type=float, default=.68)
    args = parser.parse_args()
    assert 0 <= args.shard_index < args.num_shards
    inputs = args.root / 'benchmarks/mvr15/inputs'
    questions = {q['id']: q for q in rows(inputs / 'questions.jsonl.gz') if q['source'] in ORDER}
    assert len(questions) == 22964
    heads = {}
    for builder in ['dataset', 'rawgui']:
        for head in rows(inputs / (builder + '_' + args.language + '.jsonl.gz')):
            if head['id'] in questions:
                heads[head['id']] = head
    assert set(heads) == set(questions)
    # Match the archived group assignment, with configurable shard count.
    ordered = sorted(questions.values(), key=lambda q: (hashlib.sha256(q['group_id'].encode()).hexdigest(), q['id']))
    groups = list(dict.fromkeys(q['group_id'] for q in ordered))
    assigned = {group: i % args.num_shards for i, group in enumerate(groups)}
    selected = [q for q in ordered if assigned[q['group_id']] == args.shard_index]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous = list(rows(args.output)) if args.output.exists() else []
    assert len(previous) == len({r['id'] for r in previous})
    assert all(r['label'] == args.label and r['language'] == args.language and r['model'] == args.model for r in previous)
    done = {r['id'] for r in previous}
    assert done <= {q['id'] for q in selected}
    queue = collections.deque(q for q in selected if q['id'] not in done)
    if queue:
        from PIL import Image
        from vllm import LLMEngine, EngineArgs, SamplingParams
        from vllm.sampling_params import RequestOutputKind
        engine = LLMEngine.from_engine_args(EngineArgs(model=args.model, dtype='bfloat16',
            tensor_parallel_size=1, max_model_len=131072, gpu_memory_utilization=args.memory_utilization,
            enforce_eager=True, max_num_seqs=8, max_num_batched_tokens=8192,
            enable_chunked_prefill=True, async_scheduling=False, enable_prefix_caching=False,
            disable_log_stats=True, seed=42, limit_mm_per_prompt={'image': 32, 'video': 0},
            mm_processor_kwargs=IMAGE_PROCESSING))
        tok = engine.get_tokenizer()
        suffix = tok.encode('<think>\n', add_special_tokens=False)
        assert suffix == [248068, 198], 'Unexpected tokenizer; use the recorded Qwen3.5 vocabulary.'
        sampling = SamplingParams(**GENERATION, output_kind=RequestOutputKind.DELTA)
        active, aliases = {}, {}
        try:
            with args.output.open('a', encoding='utf-8', buffering=1) as out:
                while queue or active:
                    while queue and len(active) < 8:
                        q = queue.popleft()
                        head = heads[q['id']]
                        images = []
                        for name in head['images']:
                            with Image.open(resolve_image(args.root, name)) as image:
                                images.append(image.convert('RGB'))
                        key = args.label + '.' + args.language + '.' + q['id']
                        prompt = head['head_token_ids'] + suffix
                        request_id = engine.add_request(key, {'prompt_token_ids': prompt,
                            'multi_modal_data': {'image': images}}, sampling)
                        aliases[request_id] = key
                        aliases[key] = key
                        active[key] = dict(question=q, images=images, ids=[], text=[], prompt=prompt)
                    for result in engine.step():
                        key = aliases[result.request_id]
                        item = active[key]
                        answer = result.outputs[0]
                        item['ids'].extend(answer.token_ids)
                        item['text'].append(answer.text)
                        if not result.finished:
                            continue
                        q = item['question']
                        record = {k: q[k] for k in ['id', 'source', 'unit_id', 'group_id']}
                        record.update(label=args.label, language=args.language, model=args.model,
                            response=''.join(item['text']), token_ids=item['ids'],
                            output_tokens=len(item['ids']), finish_reason=answer.finish_reason,
                            prompt_sha256=hashlib.sha256(json.dumps(item['prompt']).encode()).hexdigest())
                        assert record['output_tokens'] <= 16384
                        out.write(json.dumps(record, ensure_ascii=False) + '\n')
                        for image in item['images']:
                            image.close()
                        del active[key]
        finally:
            for item in active.values():
                for image in item['images']:
                    image.close()
            core = getattr(engine, 'engine_core', None)
            if core and hasattr(core, 'shutdown'):
                core.shutdown()
    result = list(rows(args.output))
    assert len(result) == len({r['id'] for r in result}) == len(selected)
    write_json(args.output.with_suffix('.complete.json'), {'passed': True, 'rows': len(result),
               'model': args.model, 'label': args.label, 'language': args.language,
               'shard': args.shard_index, 'shards': args.num_shards, 'generation': GENERATION})


if __name__ == '__main__':
    main()
