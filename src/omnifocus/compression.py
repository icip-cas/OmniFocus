"""OmniFocus token compression for Qwen2.5-Omni prefill inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

USER_TOKEN_ID = 872


@dataclass(frozen=True)
class OmniFocusTokenIds:
    """Special token ids needed to locate text, video, and audio spans."""

    audio_token_id: int
    audio_start_token_id: int
    audio_end_token_id: int
    video_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    bos_token_id: int
    eos_token_id: int
    user_token_id: int = USER_TOKEN_ID


@dataclass(frozen=True)
class OmniFocusConfig:
    """Compression budget and chunk-level drop-ratio bounds."""

    audio_drop_ratio: float
    video_drop_ratio: float
    min_chunk_drop_ratio: float = 0.35
    max_chunk_drop_ratio: float = 0.75

    def __post_init__(self) -> None:
        for name in ("audio_drop_ratio", "video_drop_ratio", "min_chunk_drop_ratio", "max_chunk_drop_ratio"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
            object.__setattr__(self, name, value)
        if self.min_chunk_drop_ratio > self.max_chunk_drop_ratio:
            raise ValueError("min_chunk_drop_ratio must be <= max_chunk_drop_ratio")


def _find_token_positions(tokens: List[int], token_id: int) -> List[int]:
    return [idx for idx, token in enumerate(tokens) if token == token_id]


def _find_matching_end(tokens: List[int], start_idx: int, end_token_id: int) -> int:
    for idx in range(start_idx + 1, len(tokens)):
        if tokens[idx] == end_token_id:
            return idx
    return len(tokens)


def _build_multimodal_token_mappings_for_sample(
    sample_ids: torch.Tensor,
    sample_embeds: torch.Tensor,
    token_ids: OmniFocusTokenIds,
    token_list: Optional[List[int]] = None,
) -> Dict[str, object]:
    del sample_embeds
    if token_list is None:
        token_list = sample_ids.tolist()
    vision_start_positions = _find_token_positions(token_list, token_ids.vision_start_token_id)

    multimodal_spans: List[Dict[str, int]] = []
    for vision_start_idx in vision_start_positions:
        audio_start_idx = vision_start_idx + 1
        if audio_start_idx >= len(token_list):
            continue
        if token_list[audio_start_idx] != token_ids.audio_start_token_id:
            continue

        audio_end_idx = _find_matching_end(token_list, audio_start_idx, token_ids.audio_end_token_id)
        if audio_end_idx >= len(token_list):
            continue

        vision_end_idx = _find_matching_end(token_list, audio_end_idx, token_ids.vision_end_token_id)
        if vision_end_idx >= len(token_list):
            continue

        multimodal_spans.append(
            {
                "vision_start_idx": vision_start_idx,
                "audio_start_idx": audio_start_idx,
                "start_idx": audio_start_idx + 1,
                "audio_end_idx": audio_end_idx,
                "end_idx": audio_end_idx,
                "vision_end_idx": vision_end_idx,
            }
        )

    return {"multimodal_spans": multimodal_spans}


def _build_chunk_mappings_for_sample(
    sample_ids: torch.Tensor,
    sample_embeds: torch.Tensor,
    token_ids: OmniFocusTokenIds,
    token_list: Optional[List[int]] = None,
) -> Dict[str, object]:
    if token_list is None:
        token_list = sample_ids.tolist()
    multimodal_mapping = _build_multimodal_token_mappings_for_sample(
        sample_ids=sample_ids,
        sample_embeds=sample_embeds,
        token_ids=token_ids,
        token_list=token_list,
    )

    chunk_mappings: List[Dict[str, object]] = []
    for span_idx, span in enumerate(multimodal_mapping["multimodal_spans"]):
        cursor = span["start_idx"]
        chunk_idx = 0
        while cursor < span["end_idx"]:
            video_indices: List[int] = []
            while cursor < span["end_idx"] and token_list[cursor] == token_ids.video_token_id:
                video_indices.append(cursor)
                cursor += 1

            audio_indices: List[int] = []
            while cursor < span["end_idx"] and token_list[cursor] == token_ids.audio_token_id:
                audio_indices.append(cursor)
                cursor += 1

            if not video_indices and not audio_indices:
                cursor += 1
                continue

            video_index_tensor = torch.as_tensor(video_indices, dtype=torch.long, device=sample_embeds.device)
            audio_index_tensor = torch.as_tensor(audio_indices, dtype=torch.long, device=sample_embeds.device)
            video_features = (
                sample_embeds.index_select(0, video_index_tensor)
                if video_index_tensor.numel() > 0
                else sample_embeds.new_zeros((0, sample_embeds.shape[-1]))
            )
            audio_features = (
                sample_embeds.index_select(0, audio_index_tensor)
                if audio_index_tensor.numel() > 0
                else sample_embeds.new_zeros((0, sample_embeds.shape[-1]))
            )
            chunk_mappings.append(
                {
                    "span_idx": span_idx,
                    "chunk_idx": chunk_idx,
                    "video_indices": video_indices,
                    "audio_indices": audio_indices,
                    "video_index_tensor": video_index_tensor,
                    "audio_index_tensor": audio_index_tensor,
                    "video_features": video_features,
                    "audio_features": audio_features,
                }
            )
            chunk_idx += 1

    multimodal_mapping["chunk_mappings"] = chunk_mappings
    return multimodal_mapping


def _build_query_token_mapping_for_sample(
    sample_ids: torch.Tensor,
    sample_embeds: torch.Tensor,
    multimodal_spans: List[Dict[str, int]],
    token_ids: OmniFocusTokenIds,
    token_list: Optional[List[int]] = None,
) -> Dict[str, object]:
    if token_list is None:
        token_list = sample_ids.tolist()

    query_start_idx = None
    for idx in range(len(token_list) - 1):
        if token_list[idx] == token_ids.bos_token_id and token_list[idx + 1] == token_ids.user_token_id:
            query_start_idx = idx + 2
            break

    if query_start_idx is None:
        return {
            "query_start_idx": None,
            "query_end_idx": None,
            "query_token_indices": [],
            "query_token_ids": [],
            "query_features": sample_embeds.new_zeros((0, sample_embeds.shape[-1])),
        }

    query_end_idx = len(token_list)
    for idx in range(query_start_idx, len(token_list)):
        if token_list[idx] == token_ids.eos_token_id:
            query_end_idx = idx
            break

    excluded_indices = set()
    for span in multimodal_spans:
        excluded_indices.update(range(span["vision_start_idx"], span["vision_end_idx"] + 1))

    special_token_ids = {
        token_ids.bos_token_id,
        token_ids.user_token_id,
        token_ids.eos_token_id,
        token_ids.audio_token_id,
        token_ids.audio_start_token_id,
        token_ids.audio_end_token_id,
        token_ids.video_token_id,
        token_ids.vision_start_token_id,
        token_ids.vision_end_token_id,
    }

    query_token_indices = [
        idx
        for idx in range(query_start_idx, query_end_idx)
        if idx not in excluded_indices and token_list[idx] not in special_token_ids
    ]
    query_token_ids = [token_list[idx] for idx in query_token_indices]
    query_features = (
        sample_embeds[query_token_indices]
        if query_token_indices
        else sample_embeds.new_zeros((0, sample_embeds.shape[-1]))
    )

    return {
        "query_start_idx": query_start_idx,
        "query_end_idx": query_end_idx,
        "query_token_indices": query_token_indices,
        "query_token_ids": query_token_ids,
        "query_features": query_features,
    }


def _normalize_features(features: torch.Tensor) -> torch.Tensor:
    if features.numel() == 0:
        return features.float()
    return torch.nn.functional.normalize(features.float(), dim=-1)


def _get_chunk_normalized_features(chunk: Dict[str, object], modality: str) -> torch.Tensor:
    cache_key = f"{modality}_normalized_features"
    if cache_key not in chunk:
        chunk[cache_key] = _normalize_features(chunk[f"{modality}_features"])
    return chunk[cache_key]


def _mean_pool_normalized_features(normalized_features: torch.Tensor) -> torch.Tensor:
    if normalized_features.numel() == 0:
        return normalized_features.new_zeros((normalized_features.shape[-1],), dtype=torch.float32)
    pooled = normalized_features.mean(dim=0)
    return torch.nn.functional.normalize(pooled.unsqueeze(0), dim=-1).squeeze(0)


def _get_chunk_mean_feature(chunk: Dict[str, object], modality: str) -> torch.Tensor:
    cache_key = f"{modality}_mean_feature"
    if cache_key not in chunk:
        chunk[cache_key] = _mean_pool_normalized_features(_get_chunk_normalized_features(chunk, modality))
    return chunk[cache_key]


def _pool_query_features(query_features: torch.Tensor) -> torch.Tensor:
    if query_features.numel() == 0:
        return query_features.new_zeros((query_features.shape[-1],), dtype=torch.float32)
    normalized_query = _normalize_features(query_features)
    pooled_query = normalized_query.mean(dim=0)
    return torch.nn.functional.normalize(pooled_query.unsqueeze(0), dim=-1).squeeze(0)


def _max_normalized_similarity_to_query(
    normalized_modality_features: torch.Tensor,
    pooled_query: torch.Tensor,
) -> torch.Tensor:
    if normalized_modality_features.numel() == 0 or pooled_query.numel() == 0:
        return normalized_modality_features.new_tensor(0.0, dtype=torch.float32)
    similarity = normalized_modality_features @ pooled_query
    return similarity.max()


def _compute_chunk_level_query_scores(
    chunk_mappings: List[Dict[str, object]],
    query_features: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    pooled_query = _pool_query_features(query_features)
    if pooled_query.numel() == 0:
        zero_scores = torch.zeros(len(chunk_mappings), dtype=torch.float32, device=query_features.device)
        return {"video_scores": zero_scores, "audio_scores": zero_scores.clone()}

    video_scores = []
    audio_scores = []
    for chunk in chunk_mappings:
        video_scores.append(_max_normalized_similarity_to_query(_get_chunk_normalized_features(chunk, "video"), pooled_query))
        audio_scores.append(_max_normalized_similarity_to_query(_get_chunk_normalized_features(chunk, "audio"), pooled_query))

    if video_scores:
        video_scores = torch.stack(video_scores).to(dtype=torch.float32, device=query_features.device)
    else:
        video_scores = torch.zeros(0, dtype=torch.float32, device=query_features.device)
    if audio_scores:
        audio_scores = torch.stack(audio_scores).to(dtype=torch.float32, device=query_features.device)
    else:
        audio_scores = torch.zeros(0, dtype=torch.float32, device=query_features.device)

    return {"video_scores": video_scores, "audio_scores": audio_scores}


def _compute_compression_scores(chunk_scores: torch.Tensor) -> torch.Tensor:
    if chunk_scores.numel() == 0:
        return chunk_scores.new_zeros((0,), dtype=torch.float32)
    return 1.0 - torch.softmax(chunk_scores.float(), dim=0)


def _compute_chunk_drop_ratios(
    chunk_token_counts: List[int],
    compression_scores: torch.Tensor,
    total_drop_ratio: float,
    min_chunk_drop_ratio: float,
    max_chunk_drop_ratio: float,
) -> torch.Tensor:
    if len(chunk_token_counts) == 0:
        return torch.zeros(0, dtype=torch.float32)

    ratios = [0.0] * len(chunk_token_counts)
    active_indices = [idx for idx, count in enumerate(chunk_token_counts) if count > 0]
    if not active_indices or total_drop_ratio <= 0:
        return torch.tensor(ratios, dtype=torch.float32)

    score_values = compression_scores.detach().float().cpu().tolist()
    active_scores = [float(score_values[idx]) for idx in active_indices]
    if len(active_scores) == 1:
        base_ratios = [float(total_drop_ratio)]
    else:
        score_min = min(active_scores)
        score_max = max(active_scores)
        if abs(score_max - score_min) <= (1e-8 + 1e-5 * abs(score_max)):
            normalized_scores = [0.5] * len(active_scores)
        else:
            score_range = score_max - score_min
            normalized_scores = [(score - score_min) / score_range for score in active_scores]
        base_ratios = [
            min_chunk_drop_ratio + score * (max_chunk_drop_ratio - min_chunk_drop_ratio)
            for score in normalized_scores
        ]

    target_ratio = float(total_drop_ratio)
    if target_ratio < min_chunk_drop_ratio or target_ratio > max_chunk_drop_ratio:
        adjusted_active_ratios = [min(max(target_ratio, 0.0), 1.0)] * len(base_ratios)
    else:
        active_counts = [float(chunk_token_counts[idx]) for idx in active_indices]
        target_drop = target_ratio * sum(active_counts)
        left = -1.0
        right = 1.0
        for _ in range(40):
            left_drop = sum(
                min(max(ratio + left, min_chunk_drop_ratio), max_chunk_drop_ratio) * count
                for ratio, count in zip(base_ratios, active_counts)
            )
            right_drop = sum(
                min(max(ratio + right, min_chunk_drop_ratio), max_chunk_drop_ratio) * count
                for ratio, count in zip(base_ratios, active_counts)
            )
            if left_drop <= target_drop <= right_drop:
                break
            left *= 2.0
            right *= 2.0

        for _ in range(50):
            mid = (left + right) / 2.0
            current_drop = sum(
                min(max(ratio + mid, min_chunk_drop_ratio), max_chunk_drop_ratio) * count
                for ratio, count in zip(base_ratios, active_counts)
            )
            if current_drop < target_drop:
                left = mid
            else:
                right = mid
        adjusted_active_ratios = [
            min(max(ratio + right, min_chunk_drop_ratio), max_chunk_drop_ratio) for ratio in base_ratios
        ]

    for active_idx, ratio in zip(active_indices, adjusted_active_ratios):
        ratios[active_idx] = float(ratio)
    return torch.tensor(ratios, dtype=torch.float32)


def _compute_chunk_drop_counts(
    chunk_token_counts: List[int],
    chunk_drop_ratios: torch.Tensor,
    total_drop_ratio: float,
) -> List[int]:
    if len(chunk_token_counts) == 0:
        return []

    total_tokens = int(sum(chunk_token_counts))
    if total_tokens == 0 or total_drop_ratio <= 0:
        return [0] * len(chunk_token_counts)

    target_total_drop = int(round(total_tokens * total_drop_ratio))
    ratios = chunk_drop_ratios.tolist() if isinstance(chunk_drop_ratios, torch.Tensor) else list(chunk_drop_ratios)
    desired_drop = [float(count) * float(ratio) for count, ratio in zip(chunk_token_counts, ratios)]
    drop_counts = [min(int(value), int(count)) for value, count in zip(desired_drop, chunk_token_counts)]

    remaining = target_total_drop - sum(drop_counts)
    if remaining > 0:
        fractional = [value - float(count) for value, count in zip(desired_drop, drop_counts)]
        while remaining > 0:
            valid_indices = [
                idx for idx, (count, dropped) in enumerate(zip(chunk_token_counts, drop_counts)) if dropped < count
            ]
            if not valid_indices:
                break
            chosen = max(valid_indices, key=lambda idx: fractional[idx])
            drop_counts[chosen] += 1
            remaining -= 1
    elif remaining < 0:
        fractional = [value - float(count) for value, count in zip(desired_drop, drop_counts)]
        while remaining < 0:
            valid_indices = [idx for idx, dropped in enumerate(drop_counts) if dropped > 0]
            if not valid_indices:
                break
            chosen = min(valid_indices, key=lambda idx: fractional[idx])
            drop_counts[chosen] -= 1
            remaining += 1

    return drop_counts


def _min_max_normalize(scores: torch.Tensor) -> torch.Tensor:
    if scores.numel() == 0:
        return scores.new_zeros((0,), dtype=torch.float32)
    scores = scores.float()
    score_min = scores.min()
    score_max = scores.max()
    if torch.isclose(score_min, score_max):
        return torch.ones_like(scores)
    return (scores - score_min) / (score_max - score_min)


def _select_tokens_by_dual_scores(
    token_indices: List[int],
    normalized_modality: torch.Tensor,
    modality_mean: torch.Tensor,
    cross_mean: torch.Tensor,
    keep_count: int,
    index_tensor: torch.Tensor,
) -> torch.Tensor:
    token_count = len(token_indices)
    keep_count = max(0, min(keep_count, token_count))
    if token_count == 0:
        return index_tensor
    if keep_count == 0:
        return index_tensor
    if keep_count == token_count:
        return index_tensor.new_empty((0,), dtype=torch.long)

    if cross_mean.numel() == 0:
        association_scores = torch.zeros(token_count, dtype=torch.float32, device=normalized_modality.device)
    else:
        association_scores = normalized_modality @ cross_mean
    peak_scores = 1.0 - (normalized_modality @ modality_mean)

    normalized_association_scores = _min_max_normalize(association_scores)
    normalized_peak_scores = _min_max_normalize(peak_scores)

    association_keep_count = keep_count // 2
    peak_keep_count = keep_count - association_keep_count

    keep_mask = torch.zeros(token_count, dtype=torch.bool, device=normalized_modality.device)
    if association_keep_count > 0:
        assoc_keep = torch.topk(normalized_association_scores, k=association_keep_count, largest=True).indices
        keep_mask[assoc_keep] = True

    if peak_keep_count > 0:
        masked_peak_scores = normalized_peak_scores.masked_fill(keep_mask, -torch.inf)
        peak_keep = torch.topk(masked_peak_scores, k=peak_keep_count, largest=True).indices
        keep_mask[peak_keep] = True

    return index_tensor[~keep_mask]


def _drop_selected_tokens(token_mask: torch.Tensor, batch_idx: int, dropped_indices: torch.Tensor) -> None:
    if dropped_indices.numel() > 0:
        if dropped_indices.device != token_mask.device:
            dropped_indices = dropped_indices.to(device=token_mask.device)
        token_mask[batch_idx, dropped_indices] = False


def _omni_token_mask(
    input_ids: torch.Tensor,
    batch_multimodal_mappings: List[Dict[str, object]],
    batch_query_mappings: List[Dict[str, object]],
    config: OmniFocusConfig,
) -> torch.Tensor:
    token_mask = torch.ones_like(input_ids, dtype=torch.bool, device=input_ids.device)

    for batch_idx, (sample_multimodal, sample_query) in enumerate(zip(batch_multimodal_mappings, batch_query_mappings)):
        chunk_mappings = sample_multimodal["chunk_mappings"]
        chunk_score_outputs = _compute_chunk_level_query_scores(chunk_mappings, sample_query["query_features"])
        video_chunk_scores = chunk_score_outputs["video_scores"]
        audio_chunk_scores = chunk_score_outputs["audio_scores"]
        video_compression_scores = _compute_compression_scores(video_chunk_scores)
        audio_compression_scores = _compute_compression_scores(audio_chunk_scores)

        video_chunk_counts = [len(chunk["video_indices"]) for chunk in chunk_mappings]
        audio_chunk_counts = [len(chunk["audio_indices"]) for chunk in chunk_mappings]

        video_chunk_drop_ratios = _compute_chunk_drop_ratios(
            video_chunk_counts,
            video_compression_scores,
            config.video_drop_ratio,
            config.min_chunk_drop_ratio,
            config.max_chunk_drop_ratio,
        )
        audio_chunk_drop_ratios = _compute_chunk_drop_ratios(
            audio_chunk_counts,
            audio_compression_scores,
            config.audio_drop_ratio,
            config.min_chunk_drop_ratio,
            config.max_chunk_drop_ratio,
        )

        video_chunk_drop_counts = _compute_chunk_drop_counts(
            video_chunk_counts,
            video_chunk_drop_ratios,
            config.video_drop_ratio,
        )
        audio_chunk_drop_counts = _compute_chunk_drop_counts(
            audio_chunk_counts,
            audio_chunk_drop_ratios,
            config.audio_drop_ratio,
        )

        for chunk_idx, chunk in enumerate(chunk_mappings):
            video_drop_count = video_chunk_drop_counts[chunk_idx]
            video_keep_count = len(chunk["video_indices"]) - video_drop_count
            video_dropped_indices = _select_tokens_by_dual_scores(
                chunk["video_indices"],
                _get_chunk_normalized_features(chunk, "video"),
                _get_chunk_mean_feature(chunk, "video"),
                _get_chunk_mean_feature(chunk, "audio"),
                video_keep_count,
                chunk["video_index_tensor"],
            )
            _drop_selected_tokens(token_mask, batch_idx, video_dropped_indices)

            audio_drop_count = audio_chunk_drop_counts[chunk_idx]
            audio_keep_count = len(chunk["audio_indices"]) - audio_drop_count
            audio_dropped_indices = _select_tokens_by_dual_scores(
                chunk["audio_indices"],
                _get_chunk_normalized_features(chunk, "audio"),
                _get_chunk_mean_feature(chunk, "audio"),
                _get_chunk_mean_feature(chunk, "video"),
                audio_keep_count,
                chunk["audio_index_tensor"],
            )
            _drop_selected_tokens(token_mask, batch_idx, audio_dropped_indices)

    return token_mask


def compress_tokens(
    input_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    token_ids: OmniFocusTokenIds,
    config: OmniFocusConfig,
) -> torch.Tensor:
    """Return a boolean mask selecting tokens kept by OmniFocus.

    Args:
        input_embeds: Token embeddings with shape ``[batch, seq, hidden]`` or ``[seq, hidden]``.
        input_ids: Token ids with shape ``[batch, seq]`` or ``[seq]``.
        token_ids: Qwen2.5-Omni special token ids.
        config: Audio/video drop ratios and chunk-level drop-ratio bounds.

    Returns:
        A boolean tensor with shape ``[batch, seq]``. ``True`` means keep the token.
    """
    if input_embeds.dim() == 2:
        input_embeds = input_embeds.unsqueeze(0)
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_embeds.dim() != 3 or input_ids.dim() != 2:
        raise ValueError("input_embeds must be [B, L, D] or [L, D], and input_ids must be [B, L] or [L]")
    if input_embeds.shape[:2] != input_ids.shape:
        raise ValueError(f"input_embeds/input_ids shape mismatch: {input_embeds.shape[:2]} vs {input_ids.shape}")

    batch_multimodal_mappings = []
    batch_query_mappings = []
    for batch_idx in range(input_ids.shape[0]):
        sample_ids = input_ids[batch_idx]
        token_list = sample_ids.tolist()
        sample_multimodal_mapping = _build_chunk_mappings_for_sample(
            sample_ids=sample_ids,
            sample_embeds=input_embeds[batch_idx],
            token_ids=token_ids,
            token_list=token_list,
        )
        sample_query_mapping = _build_query_token_mapping_for_sample(
            sample_ids=sample_ids,
            sample_embeds=input_embeds[batch_idx],
            multimodal_spans=sample_multimodal_mapping["multimodal_spans"],
            token_ids=token_ids,
            token_list=token_list,
        )
        batch_multimodal_mappings.append(sample_multimodal_mapping)
        batch_query_mappings.append(sample_query_mapping)

    return _omni_token_mask(input_ids, batch_multimodal_mappings, batch_query_mappings, config)
