import pytest
import torch

from omnifocus import OmniFocusConfig, OmniFocusTokenIds, compress_tokens


TOKEN_IDS = OmniFocusTokenIds(
    audio_token_id=30,
    audio_start_token_id=11,
    audio_end_token_id=12,
    video_token_id=20,
    vision_start_token_id=10,
    vision_end_token_id=13,
    bos_token_id=1,
    eos_token_id=2,
)


def make_sample_ids():
    return torch.tensor(
        [
            1,
            872,
            101,
            102,
            2,
            10,
            11,
            20,
            20,
            30,
            30,
            20,
            20,
            30,
            30,
            12,
            13,
        ],
        dtype=torch.long,
    )


def make_embeds(input_ids, hidden_size=8):
    generator = torch.Generator().manual_seed(7)
    return torch.randn(input_ids.shape[0], hidden_size, generator=generator)


def test_compress_tokens_returns_boolean_keep_mask():
    input_ids = make_sample_ids().unsqueeze(0)
    input_embeds = make_embeds(input_ids[0]).unsqueeze(0)

    mask = compress_tokens(
        input_embeds=input_embeds,
        input_ids=input_ids,
        token_ids=TOKEN_IDS,
        config=OmniFocusConfig(audio_drop_ratio=0.5, video_drop_ratio=0.5),
    )

    assert mask.shape == input_ids.shape
    assert mask.dtype == torch.bool
    assert mask.device == input_ids.device
    assert mask.sum().item() == input_ids.numel() - 4


@pytest.mark.parametrize("idx", [0, 1, 2, 3, 4, 5, 6, 15, 16])
def test_text_and_special_tokens_are_kept(idx):
    input_ids = make_sample_ids().unsqueeze(0)
    input_embeds = make_embeds(input_ids[0]).unsqueeze(0)

    mask = compress_tokens(
        input_embeds=input_embeds,
        input_ids=input_ids,
        token_ids=TOKEN_IDS,
        config=OmniFocusConfig(audio_drop_ratio=0.5, video_drop_ratio=0.5),
    )

    assert mask[0, idx].item() is True


def test_no_multimodal_span_keeps_all_tokens():
    input_ids = torch.tensor([[1, 872, 101, 102, 2]], dtype=torch.long)
    input_embeds = torch.randn(1, input_ids.shape[1], 8)

    mask = compress_tokens(
        input_embeds=input_embeds,
        input_ids=input_ids,
        token_ids=TOKEN_IDS,
        config=OmniFocusConfig(audio_drop_ratio=0.5, video_drop_ratio=0.5),
    )

    assert mask.all().item() is True


def test_batch_inputs_are_supported():
    sample_ids = make_sample_ids()
    input_ids = torch.stack([sample_ids, sample_ids], dim=0)
    input_embeds = torch.stack([make_embeds(sample_ids), make_embeds(sample_ids) + 0.1], dim=0)

    mask = compress_tokens(
        input_embeds=input_embeds,
        input_ids=input_ids,
        token_ids=TOKEN_IDS,
        config=OmniFocusConfig(audio_drop_ratio=0.5, video_drop_ratio=0.5),
    )

    assert mask.shape == input_ids.shape
    assert mask.sum(dim=1).tolist() == [input_ids.shape[1] - 4, input_ids.shape[1] - 4]


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError):
        OmniFocusConfig(audio_drop_ratio=-0.1, video_drop_ratio=0.5)
    with pytest.raises(ValueError):
        OmniFocusConfig(audio_drop_ratio=0.1, video_drop_ratio=0.5, min_chunk_drop_ratio=0.8, max_chunk_drop_ratio=0.2)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        compress_tokens(
            input_embeds=torch.randn(1, 3, 8),
            input_ids=torch.ones(1, 4, dtype=torch.long),
            token_ids=TOKEN_IDS,
            config=OmniFocusConfig(audio_drop_ratio=0.5, video_drop_ratio=0.5),
        )
