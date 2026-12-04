"""Download the selected data bundle, safely extract images, prepare LF inputs."""
import argparse
import json
import tarfile
from pathlib import Path
from .io import rows, write_json, resolve_image, sha256


def extract_images(root):
    root = Path(root).resolve()
    for archive in sorted((root / 'images/shards').glob('*.tar')):
        marker = archive.with_suffix('.extracted.json')
        if marker.exists():
            continue
        with tarfile.open(archive, 'r') as tf:
            for member in tf:
                destination = (root / member.name).resolve()
                if not destination.is_relative_to(root) or not member.isfile():
                    raise ValueError('Unsafe image archive member: ' + member.name)
                if destination.exists():
                    if destination.stat().st_size != member.size:
                        raise ValueError('Conflicting image: ' + member.name)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                stream = tf.extractfile(member)
                with destination.open('wb') as target:
                    while block := stream.read(1024**2):
                        target.write(block)
        write_json(marker, {'archive': archive.name, 'sha256': sha256(archive)})


def prepare_training(root, destination, dataset='zh528k'):
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    source = root / 'data' / dataset / 'train.jsonl.gz'
    output = destination / 'train.jsonl'
    if output.exists():
        raise FileExistsError('Use a fresh training directory: ' + str(output))
    count = 0
    with output.with_suffix('.partial').open('w', encoding='utf-8') as stream:
        for row in rows(source):
            assert row['messages'][-1]['role'] == 'assistant'
            response = row['messages'][-1]['content']
            assert response.strip()
            row['images'] = [str(resolve_image(root, image)) for image in row['images']]
            # Preserve all messages; only turn portable image references into local paths.
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            count += 1
    if dataset == 'zh528k' and count != 527809:
        raise ValueError('Expected all 527809 ZhiTu training rows, got ' + str(count))
    output.with_suffix('.partial').replace(output)
    write_json(destination / 'dataset_info.json', {'zhitu_train': {
        'file_name': 'train.jsonl', 'formatting': 'sharegpt',
        'columns': {'messages': 'messages', 'images': 'images'},
        'tags': {'role_tag': 'role', 'content_tag': 'content', 'user_tag': 'user',
                 'assistant_tag': 'assistant', 'system_tag': 'system'}}})
    write_json(destination / 'prepared.json', {'rows': count, 'dataset': dataset,
               'source_sha256': sha256(source), 'train_sha256': sha256(output)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default='liataynat/ZhiTu')
    parser.add_argument('--revision', default='main', help='Pin a release commit for reproducibility.')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--dataset', default='zh528k')
    parser.add_argument('--prepare-training', type=Path)
    parser.add_argument('--local-only', action='store_true')
    parser.add_argument('--no-extract', action='store_true')
    args = parser.parse_args()
    if not args.local_only:
        from huggingface_hub import snapshot_download
        snapshot_download(args.repo, repo_type='model', revision=args.revision,
            local_dir=args.root, allow_patterns=['data/**', 'images/shards/*.tar', 'metadata/**', 'benchmarks/**'])
    if not args.no_extract:
        extract_images(args.root)
    if args.prepare_training:
        prepare_training(args.root, args.prepare_training, args.dataset)


if __name__ == '__main__':
    main()
