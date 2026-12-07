# ZhiTu-CoT-4B

ZhiTu-CoT-4B is based on Qwen3.5-4B-Base. See [the full Chinese README](README.md) for commands, data preparation, training settings, benchmark versions, and limitations.

The project team built the Chinese image reasoning training set from examples compiled from multiple sources in a published English corpus. The team's pipeline translated the questions, answers, and existing reasoning into Chinese, preserving the original images and sample IDs. It checked translations for formatting and completeness and retried or recovered failed records. The resulting **527,809 examples** were used for supervised fine-tuning of ZhiTu-CoT-4B. [Upstream English corpus from OpenDataArena](https://huggingface.co/datasets/OpenDataArena/MMVistaReason-SFT-528K)

- Model and primary corpus: https://huggingface.co/liataynat/ZhiTu
- Model plus versioned historical corpora: https://huggingface.co/liataynat/ZhiTu-All
- Code: https://github.com/liataynat/ZhiTu

The public primary HF release completed verification at 09:12 Asia/Shanghai on 2026-12-05: 527,809 training rows, 449,367 original images and final model weights, covering 112 primary asset files (121.71 GB). Both HF repositories contain the complete primary assets and the final Chinese benchmark bundle described below. Historical training corpora in ZhiTu-All remain incomplete and paused at the user's request. The GitHub code repository remains private. The HF repositories are model repositories with data under `data/`. Source attribution is retained in THIRD_PARTY_NOTICES.md. Dataset versions overlap and must not be summed as independent examples.

Training: 2 epochs, LR 1e-5, global batch 32, BF16, ZeRO-2, 32K context, full Chinese reasoning targets; visual tower/projector frozen. No RL and no benchmark checkpoint selection.

Both Hugging Face repositories provide the [final Chinese benchmark bundle](https://huggingface.co/liataynat/ZhiTu/tree/main/benchmarks/mvr15). It covers 15 benchmarks and contains 22,964 evaluation rows and 16,153 original images (approximately 1.02 GB). It includes the exact frozen Chinese prompt token heads and original English judge references used for the recorded results. Download it independently with `zhitu-data --benchmarks-only`; see `docs/evaluation.md`. Historical training corpora remain paused.

Training environment and installation: `docs/training_environment.md`; full observed package inventory and source fingerprint: `metadata/training_environment_observed.json` and `requirements-train-observed.lock.txt`. These observations are dated 2026-12-06, distinguished from the original core training record. The original LLaMA-Factory Git commit was not recorded. The training entry point now pins the recorded initial model revision by default.

Evaluation: 15 fixed benchmarks, native frozen input token heads with an open thinking prefix, 16,384 generated tokens, greedy decoding, repetition penalty 1.05, seed42. GUI uses strict original geometry; other tasks use official CompassVerifier CV_PROMPT on the projected final answer. MMBench V1.1 uses row accuracy; cycle accuracy is separate. Each model/language covers 22,964 rows. Chinese macro-average: 64.93 to 68.82 (+3.89 percentage points; approximately +6.00% relative).

Recorded scores are archived measurements, not a guarantee that different hardware/software/batching produces bitwise-identical outputs. The original LF commit was not recorded. See metadata for the recorded environment.
