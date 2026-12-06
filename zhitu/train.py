"""Generate a portable LF config or execute it inside a configured torchrun job."""
import argparse
import json
import os
from pathlib import Path
from .io import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/sft.json'))
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--base', default='Qwen/Qwen3.5-4B-Base')
    parser.add_argument('--base-revision', default='1001bb4d826a52d1f399e183466143f4da7b741b', help='Recorded initial model/processor revision; override explicitly for a different base.')
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--world-size', type=int, default=8)
    parser.add_argument('--gradient-accumulation', type=int, default=4)
    parser.add_argument('--write-config', type=Path)
    parser.add_argument('--resume', help='Explicit checkpoint only; fresh training is the default.')
    parser.add_argument('--fa-none-guard', action='store_true', help='Only for the documented Transformers 5.6.0 issue.')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    if args.world_size * cfg['per_device_train_batch_size'] * args.gradient_accumulation != 32:
        parser.error('Preserve the recorded global batch size of 32.')
    cfg.update(model_name_or_path=args.base, model_revision=args.base_revision, dataset_dir=str(args.data_dir.resolve()),
               output_dir=str(args.output_dir.resolve()), gradient_accumulation_steps=args.gradient_accumulation,
               deepspeed=str((args.config.parent / 'deepspeed_zero2.json').resolve()))
    cfg.pop('resume_from_checkpoint', None)
    if args.resume:
        cfg['resume_from_checkpoint'] = args.resume
    if args.cache_dir:
        cfg['tokenized_path'] = str(args.cache_dir.resolve())
    if args.write_config:
        write_json(args.write_config, cfg)
        print(args.write_config)
        return
    if int(os.environ.get('WORLD_SIZE', '1')) != args.world_size:
        parser.error('Launch with torchrun and the selected --world-size; this script does not allocate GPUs.')
    if args.fa_none_guard:
        from .runtime_compatibility import apply_flash_attention_none_guard
        apply_flash_attention_none_guard()
    from llamafactory.train.tuner import run_exp
    run_exp(args=cfg)


if __name__ == '__main__':
    main()
