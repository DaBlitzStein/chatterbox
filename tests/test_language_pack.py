"""Tests for Single Language Pack resolution and checkpoint discovery."""

import pytest

from chatterbox.mtl_tts import (
    DEFAULT_MULTILINGUAL_T3_MODEL,
    LANGUAGE_PACKS,
    MULTILINGUAL_T3_MODELS,
    REPO_ID,
    _first_existing,
    _resolve_multilingual_t3_model,
    _resolve_repo_id,
)


def test_default_and_named_checkpoints_unchanged():
    assert _resolve_multilingual_t3_model(None) == DEFAULT_MULTILINGUAL_T3_MODEL
    assert _resolve_multilingual_t3_model("v2") == MULTILINGUAL_T3_MODELS["v2"]
    assert _resolve_multilingual_t3_model("v3") == MULTILINGUAL_T3_MODELS["v3"]


def test_explicit_filename_passes_through():
    assert _resolve_multilingual_t3_model("custom.safetensors") == "custom.safetensors"


@pytest.mark.parametrize("pack", sorted(LANGUAGE_PACKS))
def test_language_packs_resolve_to_own_repo_and_weights(pack):
    assert _resolve_multilingual_t3_model(pack) == LANGUAGE_PACKS[pack]["t3_model"]
    assert _resolve_repo_id(pack) == LANGUAGE_PACKS[pack]["repo_id"]
    assert _resolve_repo_id(pack) != REPO_ID


@pytest.mark.parametrize("t3_model", [None, "v2", "v3", "custom.safetensors"])
def test_non_pack_checkpoints_use_base_repo(t3_model):
    assert _resolve_repo_id(t3_model) == REPO_ID


def test_unknown_checkpoint_mentions_packs():
    with pytest.raises(ValueError, match="language pack"):
        _resolve_multilingual_t3_model("does-not-exist")


def test_first_existing_prefers_earlier_candidates(tmp_path):
    (tmp_path / "s3gen.pt").touch()
    (tmp_path / "s3gen_v3.pt").touch()
    found = _first_existing(tmp_path, ["s3gen.pt", "s3gen_v3.pt"])
    assert found.name == "s3gen.pt"


def test_first_existing_falls_back_to_pack_filename(tmp_path):
    """Language packs ship the decoder as s3gen_v3.pt."""
    (tmp_path / "s3gen_v3.pt").touch()
    found = _first_existing(tmp_path, ["s3gen.pt", "s3gen_v3.pt"])
    assert found.name == "s3gen_v3.pt"


def test_first_existing_returns_none_when_absent(tmp_path):
    assert _first_existing(tmp_path, ["nope.pt"]) is None
