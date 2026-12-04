"""Process-local upstream FA optional-sink guard; never writes shared packages."""
import hashlib
import inspect
from pathlib import Path


def apply_flash_attention_none_guard():
    import transformers
    from transformers.integrations import flash_attention as module

    function = module.flash_attention_forward
    if getattr(function, '_zhitu_none_guard', False):
        return function._zhitu_none_guard
    source = inspect.getsource(function)
    before = 's_aux=s_aux.to(query.dtype),'
    after = 's_aux=(s_aux.to(query.dtype) if s_aux is not None else None),'
    assert transformers.__version__ == '5.6.0', transformers.__version__
    assert source.count(before) == 1, 'Unexpected FlashAttention source; inspect before changing'
    path = Path(inspect.getsourcefile(function))
    package_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    repaired_source = source.replace(before, after)
    namespace = dict(function.__globals__)
    exec(compile(repaired_source, '<zhitu_process_local_fa_none_guard>', 'exec'), namespace)
    repaired = namespace[function.__name__]
    assert repaired.__code__.co_freevars == function.__code__.co_freevars
    assert inspect.signature(repaired) == inspect.signature(function)
    # Preserve the existing function object used by all attention registries.
    function.__code__ = repaired.__code__
    assert hashlib.sha256(path.read_bytes()).hexdigest() == package_hash
    evidence = {
        'transformers': transformers.__version__,
        'change': 'Convert optional attention sink to dtype only when not None',
        'upstream_issue': 'https://github.com/huggingface/transformers/issues/45588',
        'scope': 'this Python process only',
        'shared_package_file': str(path),
        'shared_package_sha256_before_and_after': package_hash,
        'original_function_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'repaired_function_sha256': hashlib.sha256(repaired_source.encode()).hexdigest(),
        'attention_backend_unchanged': 'flash_attention_2',
        'data_and_training_hyperparameters_changed': False,
    }
    function._zhitu_none_guard = evidence
    return evidence
