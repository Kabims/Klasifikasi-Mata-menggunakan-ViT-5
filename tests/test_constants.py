"""Tests for project constants."""

import pytest
from eyevit5.constants import (
    LABELS,
    LABEL_NAMES,
    NUM_LABELS,
    IMG_SIZE,
    PATCH_SIZE,
    EMBED_DIM,
    NUM_PATCHES,
    NUM_REGISTERS,
    NUM_TOKENS,
)


def test_labels_order_and_length():
    expected_labels = ["N", "D", "G", "C", "A", "H", "M", "O"]
    assert LABELS == expected_labels
    assert len(LABELS) == 8
    assert NUM_LABELS == 8
    assert len(LABEL_NAMES) == 8


def test_token_geometry():
    assert IMG_SIZE == 224
    assert PATCH_SIZE == 16
    assert EMBED_DIM == 384
    assert NUM_PATCHES == 196
    assert NUM_REGISTERS == 4
    # CLS (1) + Patches (196) + Registers (4) = 201
    assert NUM_TOKENS == 201
