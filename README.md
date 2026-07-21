<div align="center">

# OmniFocus: Query-Guided Token Compression for Qwen2.5-Omni

**Training-free audio-video token compression for faster multimodal prefill.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-ee4c2c.svg)](#installation)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Overview](#overview) | [Method](#method) | [Installation](#installation) | [DailyOmni Evaluation](#dailyomni-evaluation) | [Citation](#citation)

</div>

## What's New

- **[2026.07]** Released OmniFocus implementation.

## Overview

**OmniFocus** is a lightweight token compression method for Omni models. It reduces audio/video tokens before generation by focusing compute on query-relevant multimodal content.

## Method

OmniFocus produces a boolean keep/drop mask over the prefill input sequence.

1. **Chunk audio-video tokens.** The method locates Qwen2.5-Omni multimodal spans and splits consecutive video/audio tokens into temporal chunks.
2. **Score chunk-query relevance.** It pools the user query embedding and computes each chunk's maximum cosine similarity to the query.
3. **Allocate compression budgets.** Less relevant chunks receive higher drop ratios, while relevant chunks are protected under bounded chunk-level drop ratios.
4. **Select tokens inside each chunk.** The method keeps tokens with strong cross-modal association and intra-modal peakness.

Default DailyOmni presets:

| Target Retained Ratio | Audio Drop Ratio | Video Drop Ratio |
| :---: | :---: | :---: |
| 35% | 0.40 | 0.61 |
| 25% | 0.50 | 0.63 |

## Code Structure

```text
omnifocus/
|-- src/
|   |-- omnifocus/
|   |   |-- compression.py              # Core OmniFocus algorithm
|   |   |-- integration.py              # enable_omnifocus / disable_omnifocus
|   |   `-- modeling_qwen2_5_omni.py    # Qwen2.5-Omni with OmniFocus prefill hook
|   `-- qwen_omni_utils/                # Vendored audio/video preprocessing utilities
|-- examples/
|   `-- daily_omni_eval.py              # Minimal DailyOmni evaluation
|-- tests/
|   `-- test_compression.py             # Synthetic compression tests
`-- pyproject.toml
```

## Installation

```bash
cd omnifocus
uv sync --extra eval --extra dev
```

Core usage only requires PyTorch and Transformers. The `eval` extra installs video/audio dependencies needed by the DailyOmni example.

## Quick Start

### Use the Core Compression API

```python
from omnifocus import OmniFocusConfig, OmniFocusTokenIds, compress_tokens

mask = compress_tokens(
    input_embeds=input_embeds,  # [batch, seq, hidden]
    input_ids=input_ids,        # [batch, seq]
    token_ids=OmniFocusTokenIds(
        audio_token_id=audio_token_id,
        audio_start_token_id=audio_start_token_id,
        audio_end_token_id=audio_end_token_id,
        video_token_id=video_token_id,
        vision_start_token_id=vision_start_token_id,
        vision_end_token_id=vision_end_token_id,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
    ),
    config=OmniFocusConfig(
        audio_drop_ratio=0.40,
        video_drop_ratio=0.61,
    ),
)
```

`mask` is a boolean tensor with the same batch and sequence dimensions as `input_ids`. `True` means keep the token.

### Enable OmniFocus in Qwen2.5-Omni

```python
from transformers import Qwen2_5OmniProcessor
from omnifocus import enable_omnifocus
from omnifocus.modeling_qwen2_5_omni import Qwen2_5OmniForConditionalGeneration

model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    "/path/to/Qwen2.5-Omni-3B",
    device_map="cuda:0",
    torch_dtype="auto",
    attn_implementation="flash_attention_2",
    enable_audio_output=False,
)
processor = Qwen2_5OmniProcessor.from_pretrained("/path/to/Qwen2.5-Omni-3B")

enable_omnifocus(model, audio_drop_ratio=0.40, video_drop_ratio=0.61)
```

## DailyOmni Evaluation

Prepare the original DailyOmni layout:

```text
/path/to/DailyOmni/qa.json
/path/to/DailyOmni/Videos/<video_id>/<video_id>_video.mp4
```

Run a one-sample smoke test:

```bash
uv run --extra eval python examples/daily_omni_eval.py \
  --model-path /path/to/Qwen2.5-Omni-3B \
  --video-base-dir /path/to/DailyOmni/Videos \
  --qa-json /path/to/DailyOmni/qa.json \
  --output-dir outputs/daily_omni_smoke \
  --limit 1 \
  --retained-ratio 35 \
  --attn-implementation flash_attention_2
```

Outputs:

```text
outputs/daily_omni_smoke/results.json
outputs/daily_omni_smoke/meta_results.json
```

You can override the preset ratios explicitly:

```bash
uv run --extra eval python examples/daily_omni_eval.py \
  --model-path /path/to/Qwen2.5-Omni-3B \
  --video-base-dir /path/to/DailyOmni/Videos \
  --qa-json /path/to/DailyOmni/qa.json \
  --output-dir outputs/custom_ratio \
  --audio-drop-ratio 0.40 \
  --video-drop-ratio 0.61
```

## License

This project is released under the MIT License. Qwen2.5-Omni model weights, processors, and datasets are not included and should be used according to their original licenses.

## Citation

If OmniFocus is useful for your research, please cite the paper:

```bibtex
@misc{omnifocus2026,
  title        = {OmniFocus: Query-Guided Modality-Balanced Token Compression for Omni-Modal Large Language Models},
  author       = {Cao, Shijie and Zhang, Qingyu and Yu, Boxi and Zhang, Yuzhong and Cao, Boxi and Lu, Yaojie and Lin, Hongyu and Han, Xianpei and Sun, Le},
  year         = {2026},
  eprint       = {2607.03050},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url          = {https://arxiv.org/abs/2607.03050}
}
```
