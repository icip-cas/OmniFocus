"""Minimal DailyOmni evaluation script for OmniFocus.

The script expects users to provide local Qwen2.5-Omni weights and DailyOmni
assets. It does not ship model weights, videos, or annotations.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from tqdm import tqdm
from transformers import Qwen2_5OmniProcessor

from omnifocus import enable_omnifocus
from omnifocus.modeling_qwen2_5_omni import Qwen2_5OmniForConditionalGeneration

try:
    from qwen_omni_utils import process_mm_info
except ImportError as exc:  # pragma: no cover - depends on optional eval extras
    raise ImportError(
        "DailyOmni evaluation requires the optional eval dependencies. Install with: "
        "uv sync --extra eval or pip install 'omnifocus[eval]'."
    ) from exc


SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)

DAILY_OMNI_PRESETS: Dict[int, Tuple[float, float]] = {
    35: (0.4, 0.61),
    25: (0.5, 0.63),
}

QA_TYPES = [
    "AV Event Alignment",
    "Comparative",
    "Context Understanding",
    "Event Sequence",
    "Inference",
    "Reasoning",
]


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def load_json(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of samples in {path}")
    return data


def get_video_path(video_id: str, video_base_dir: Path) -> Path:
    return video_base_dir / video_id / f"{video_id}_video.mp4"


def build_daily_omni_prompt(question: str, choices: Any) -> str:
    return f"""
Your task is to accurately answer multiple-choice questions based on the given video.
Select the single most accurate answer from the given choices.
Question: {question}
Choices: {choices}
Your answer should be a capital letter representing your choice: A, B, C, or D. Don't generate any other text.
"""


def build_video_conversation(video_path: Path, prompt: str) -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": str(video_path)},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def extract_answer(decoded_text: str) -> str:
    match = re.search(r"assistant\s*([\s\S]*)$", decoded_text)
    candidate = match.group(1).strip() if match else decoded_text.strip()
    letter_match = re.match(r"\s*([A-D])", candidate, re.IGNORECASE)
    return letter_match.group(1).upper() if letter_match else candidate


def evaluate_answer(model_answer: str, correct_answer: str) -> bool:
    return bool(model_answer) and model_answer.strip().upper() == correct_answer.strip().upper()


def resolve_drop_ratios(args: argparse.Namespace) -> Tuple[float, float]:
    if args.audio_drop_ratio is not None or args.video_drop_ratio is not None:
        if args.audio_drop_ratio is None or args.video_drop_ratio is None:
            raise ValueError("Set both --audio-drop-ratio and --video-drop-ratio, or neither.")
        return args.audio_drop_ratio, args.video_drop_ratio
    if args.retained_ratio not in DAILY_OMNI_PRESETS:
        raise ValueError(f"Unsupported --retained-ratio {args.retained_ratio}; choose one of {sorted(DAILY_OMNI_PRESETS)}")
    return DAILY_OMNI_PRESETS[args.retained_ratio]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-Omni + OmniFocus on DailyOmni.")
    parser.add_argument("--model-path", required=True, help="Local path or HF id for Qwen2.5-Omni weights.")
    parser.add_argument("--processor-path", default=None, help="Processor path. Defaults to --model-path.")
    parser.add_argument("--video-base-dir", required=True, type=Path, help="DailyOmni Videos directory.")
    parser.add_argument("--qa-json", required=True, type=Path, help="DailyOmni qa.json path.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for results.json and meta_results.json.")
    parser.add_argument("--device", default="cuda:0", help="Device map for from_pretrained, e.g. cuda:0 or auto.")
    parser.add_argument("--precision", default="bf16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--attn-implementation", default="flash_attention_2", choices=["flash_attention_2", "sdpa", "eager", "none"])
    parser.add_argument("--use-audio-in-video", type=str_to_bool, default=True)
    parser.add_argument("--retained-ratio", type=int, default=35, choices=sorted(DAILY_OMNI_PRESETS))
    parser.add_argument("--audio-drop-ratio", type=float, default=None)
    parser.add_argument("--video-drop-ratio", type=float, default=None)
    parser.add_argument("--min-chunk-drop-ratio", type=float, default=0.35)
    parser.add_argument("--max-chunk-drop-ratio", type=float, default=0.75)
    parser.add_argument("--limit", type=int, default=-1, help="Number of samples to run; -1 means all.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio_drop_ratio, video_drop_ratio = resolve_drop_ratios(args)
    processor_path = args.processor_path or args.model_path
    attn_impl = None if args.attn_implementation == "none" else args.attn_implementation
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    torch_dtype = dtype_map[args.precision]

    data = load_json(args.qa_json)
    if args.limit is not None and args.limit >= 0:
        data = data[: args.limit]

    print(f"Loading model: {args.model_path}")
    print(f"Attention implementation: {attn_impl}")
    print(f"OmniFocus audio/video drop ratios: {audio_drop_ratio}, {video_drop_ratio}")
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model_path,
        device_map=args.device,
        torch_dtype=torch_dtype,
        attn_implementation=attn_impl,
        enable_audio_output=False,
    )
    model.eval()
    enable_omnifocus(
        model,
        audio_drop_ratio=audio_drop_ratio,
        video_drop_ratio=video_drop_ratio,
        min_chunk_drop_ratio=args.min_chunk_drop_ratio,
        max_chunk_drop_ratio=args.max_chunk_drop_ratio,
    )

    print(f"Loading processor: {processor_path}")
    processor = Qwen2_5OmniProcessor.from_pretrained(processor_path)

    results: List[Dict[str, Any]] = []
    correct = 0
    failed = 0
    qa_type_counts = {qa_type: 0 for qa_type in QA_TYPES}
    qa_type_correct = {qa_type: 0 for qa_type in QA_TYPES}

    for item in tqdm(data, desc="DailyOmni"):
        question = item.get("Question")
        choices = item.get("Choice")
        correct_answer = item.get("Answer")
        video_id = item.get("video_id")
        qa_type = item.get("Type")
        if not all([question, choices, correct_answer, video_id]):
            failed += 1
            continue

        video_path = get_video_path(str(video_id), args.video_base_dir)
        if not video_path.exists():
            print(f"Missing video: {video_path}", file=sys.stderr)
            failed += 1
            continue

        prompt = build_daily_omni_prompt(str(question), choices)
        conversation = build_video_conversation(video_path, prompt)
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=args.use_audio_in_video)
        inputs = processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=args.use_audio_in_video,
        )
        inputs = inputs.to(model.device).to(model.dtype)

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                use_audio_in_video=args.use_audio_in_video,
                return_audio=False,
                max_new_tokens=10,
                num_beams=1,
                do_sample=False,
                eos_token_id=processor.tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        decoded_text = processor.batch_decode(
            generated[:, input_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        model_answer = extract_answer(decoded_text)
        is_correct = evaluate_answer(model_answer, str(correct_answer))
        correct += int(is_correct)
        if qa_type in qa_type_counts:
            qa_type_counts[qa_type] += 1
            qa_type_correct[qa_type] += int(is_correct)

        results.append(
            {
                "video_id": video_id,
                "question": question,
                "choices": choices,
                "correct_answer": correct_answer,
                "model_answer": model_answer,
                "raw_output": decoded_text,
                "is_correct": is_correct,
                "qa_type": qa_type,
            }
        )

    valid = len(data) - failed
    meta = {
        "statistics": {
            "correct_answers": correct,
            "valid_questions": valid,
            "failed_questions": failed,
            "overall_accuracy": (correct / valid) if valid else None,
            "qa_type_counts": qa_type_counts,
            "qa_type_correct": qa_type_correct,
        },
        "omnifocus": {
            "audio_drop_ratio": audio_drop_ratio,
            "video_drop_ratio": video_drop_ratio,
            "min_chunk_drop_ratio": args.min_chunk_drop_ratio,
            "max_chunk_drop_ratio": args.max_chunk_drop_ratio,
            "retained_ratio": args.retained_ratio,
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "meta_results.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Overall Accuracy: {correct}/{valid} = {correct / valid:.2%}" if valid else "Overall Accuracy: N/A")
    print(f"Saved outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
