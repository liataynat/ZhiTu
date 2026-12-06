"""Download the selected data bundle, safely extract images, prepare LF inputs."""
import argparse
import json
import tarfile
from pathlib import Path
from .io import rows, write_json, resolve_image, sha256
from .protocol import ORDER


def verify_benchmark_files(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'benchmarks/mvr15/manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('upload_complete'):
        raise ValueError('Benchmark publication is incomplete.')
    for spec in manifest['files']:
        path = (root / spec['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Missing or unsafe benchmark asset: ' + spec['path'])
        if path.stat().st_size != spec['bytes'] or sha256(path) != spec['sha256']:
            raise ValueError('Benchmark asset checksum mismatch: ' + spec['path'])
    return manifest


def verify_benchmark_inputs(root, manifest):
    root = Path(root).resolve()
    folder = root / 'benchmarks/mvr15'
    images = {row['relative']: row for row in rows(folder / 'image_index.jsonl.gz')}
    if len(images) != manifest['unique_original_images']:
        raise ValueError('Incomplete benchmark image index.')
    for relative, spec in images.items():
        path = resolve_image(root, relative)
        if path.stat().st_size != spec['bytes'] or sha256(path) != spec['sha256']:
            raise ValueError('Restored benchmark image checksum mismatch: ' + relative)
    questions = list(rows(folder / 'inputs/questions.jsonl.gz'))
    ids = {q['id'] for q in questions}
    if len(questions) != len(ids) or len(ids) != 22964 or {q['source'] for q in questions} != set(ORDER):
        raise ValueError('Expected the complete final 15-benchmark question set.')
    from collections import Counter
    if dict(Counter(q['source'] for q in questions)) != manifest['primary_counts']:
        raise ValueError('Benchmark membership differs from the release manifest.')
    for language in manifest['languages']:
        heads = []
        for builder in ['dataset', 'rawgui']:
            heads.extend(rows(folder / ('inputs/' + builder + '_' + language + '.jsonl.gz')))
        if len(heads) != len(ids) or {h['id'] for h in heads} != ids:
            raise ValueError('Missing or duplicated frozen prompt heads: ' + language)
        for head in heads:
            if not head['head_token_ids']:
                raise ValueError('Empty frozen prompt: ' + head['id'])
            for name in head['images']:
                if name not in images:
                    raise ValueError('Prompt references an unindexed image: ' + name)
                resolve_image(root, name)
    result = {'passed': True, 'rows': len(ids), 'images': len(images),
              'languages': manifest['languages'], 'all_image_sha256_verified': True}
    write_json(folder / 'local_verification.json', result)
    return result


def extract_images(root):
    root = Path(root).resolve()
    archives = list((root / 'images/shards').glob('*.tar'))
    archives.extend((root / 'benchmarks/mvr15/images/shards').glob('*.tar'))
    for archive in sorted(archives):
        marker = archive.with_suffix('.extracted.json')
        if marker.exists():
            continue
        with tarfile.open(archive, 'r') as tf:
            for member in tf:
                destination = (root / member.name).resolve()
                if not destination.is_relative_to(root) or not member.isfile() or not member.name.startswith('images/'):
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
    parser.add_argument('--benchmarks-only', action='store_true', help='Download only the final Chinese benchmark bundle and its original images.')
    args = parser.parse_args()
    if args.benchmarks_only and args.prepare_training:
        parser.error('--benchmarks-only cannot be combined with --prepare-training.')
    if not args.local_only:
        from huggingface_hub import snapshot_download, hf_hub_download
        patterns = ['data/**', 'images/shards/*.tar', 'metadata/**', 'benchmarks/**']
        if args.benchmarks_only:
            manifest_file = hf_hub_download(args.repo, filename='benchmarks/mvr15/manifest.json',
                repo_type='model', revision=args.revision, local_dir=args.root)
            declared = json.loads(Path(manifest_file).read_text(encoding='utf-8'))
            patterns = [spec['path'] for spec in declared['files']] + ['benchmarks/mvr15/manifest.json']
        snapshot_download(args.repo, repo_type='model', revision=args.revision,
            local_dir=args.root, allow_patterns=patterns)
    manifest = None
    if args.benchmarks_only or (args.root / 'benchmarks/mvr15/manifest.json').is_file():
        manifest = verify_benchmark_files(args.root)
    if not args.no_extract:
        extract_images(args.root)
        if manifest:
            print(json.dumps(verify_benchmark_inputs(args.root, manifest)))
    if args.prepare_training:
        prepare_training(args.root, args.prepare_training, args.dataset)


if __name__ == '__main__':
    main()
