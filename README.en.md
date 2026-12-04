# ZhiTu-CoT-4B

Chinese multimodal chain-of-thought SFT of Qwen3.5-4B-Base on 527,809 examples. See [the full Chinese README](README.md) for commands, data preparation, exact training settings, benchmark versions, and limitations.

- Model and primary corpus: https://huggingface.co/liataynat/ZhiTu
- Model plus versioned historical corpora: https://huggingface.co/liataynat/ZhiTu-All
- Code: https://github.com/liataynat/ZhiTu

The current delivery is the private GitHub code repository. Both HF names above are planned destinations: HF repository creation and large-file uploads are on hold, and download/inference examples require those future uploads. The planned HF repositories are model repositories with data under `data/`. Source attribution is retained in THIRD_PARTY_NOTICES.md. Dataset versions overlap and must not be summed as independent examples.

Training: 2 epochs, LR 1e-5, global batch 32, BF16, ZeRO-2, 32K context, full Chinese reasoning targets; visual tower/projector frozen. No RL and no benchmark checkpoint selection.

Evaluation: 15 fixed benchmarks, native frozen input token heads with an open thinking prefix, 16,384 generated tokens, greedy decoding, repetition penalty 1.05, seed42. GUI uses strict original geometry; other tasks use official CompassVerifier CV_PROMPT on the projected final answer. MMBench V1.1 uses row accuracy; cycle accuracy is separate. Each model/language covers 22,964 rows. Chinese macro-average: 64.93 to 68.82 (+3.89 percentage points; approximately +6.00% relative).

Recorded scores are archived measurements, not a guarantee that different hardware/software/batching produces bitwise-identical outputs. The original LF commit was not recorded. See metadata for the recorded environment.
