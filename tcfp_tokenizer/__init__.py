"""TCFP Tokenizer — code tokenizer aligned to FP8 tensor core training.

Vocabulary of 49,152 tokens (384 x 128) using byte-level BPE with a
GPT-4-derived pre-tokenization regex and individual digit splitting.
Designed for peak throughput with TCFP's FP8 dual-GEMM kernels.
"""

from __future__ import annotations

from tcfp_tokenizer.alignment import AlignmentReport, check_alignment, suggest_vocab_size
from tcfp_tokenizer.config import TokenizerConfig
from tcfp_tokenizer.constants import (
    CHATML_TEMPLATE,
    PRETOKENIZE_REGEX,
    SPECIAL_TOKENS,
    VOCAB_SIZE,
)
from tcfp_tokenizer.training import train_tokenizer
from tcfp_tokenizer.validation import ValidationReport, validate_tokenizer
from tcfp_tokenizer.wrapper import TCFPTokenizer

__all__ = [
    "AlignmentReport",
    "CHATML_TEMPLATE",
    "PRETOKENIZE_REGEX",
    "SPECIAL_TOKENS",
    "TCFPTokenizer",
    "TokenizerConfig",
    "VOCAB_SIZE",
    "ValidationReport",
    "check_alignment",
    "suggest_vocab_size",
    "train_tokenizer",
    "validate_tokenizer",
]

__version__ = "0.1.0"
