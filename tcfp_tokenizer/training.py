"""BPE training pipeline using HuggingFace tokenizers.

Builds a byte-level BPE tokenizer with a GPT-4-style pre-tokenization
regex (individual digit splitting), trains on a user-provided corpus,
registers special tokens at exact end-of-vocabulary IDs, and saves the
result as a single JSON file.
"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Regex, Tokenizer, models, trainers
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split

from tcfp_tokenizer.config import TokenizerConfig
from tcfp_tokenizer.constants import PRETOKENIZE_REGEX
from tcfp_tokenizer.special_tokens import register_special_tokens


def build_tokenizer_pipeline(
    config: TokenizerConfig,
) -> tuple[Tokenizer, trainers.BpeTrainer]:
    """Construct the tokenizer and trainer objects (before training).

    The pre-tokenizer is a two-stage sequence:

    1. **Split** with the GPT-4-derived regex — segments text into
       contractions, words, individual digits, punctuation runs, and
       whitespace groups.  ``behavior="isolated"`` prevents BPE merges
       across segment boundaries.
    2. **ByteLevel** — maps every byte to a visible Unicode character so
       the BPE operates on a closed 256-symbol alphabet with no UNK.

    Returns
    -------
    tuple[Tokenizer, BpeTrainer]
        Ready to call ``tokenizer.train(files=..., trainer=trainer)``.
    """
    tokenizer = Tokenizer(models.BPE())

    # Pre-tokenizer: GPT-4 regex → byte-level encoding
    tokenizer.pre_tokenizer = Sequence(
        [
            Split(
                pattern=Regex(PRETOKENIZE_REGEX),
                behavior="isolated",
            ),
            ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        ]
    )

    # Decoder must mirror the pre-tokenizer's byte-level encoding
    tokenizer.decoder = ByteLevelDecoder()

    # BPE trainer — trains exactly bpe_vocab_size tokens (256 base + merges).
    # Special tokens are registered *after* training to guarantee exact IDs.
    trainer = trainers.BpeTrainer(
        vocab_size=config.bpe_vocab_size,
        min_frequency=config.min_frequency,
        show_progress=config.show_progress,
        initial_alphabet=ByteLevel.alphabet(),
        special_tokens=[],
    )

    return tokenizer, trainer


def train_tokenizer(
    config: TokenizerConfig,
    corpus_files: list[Path] | None = None,
) -> Tokenizer:
    """Full training pipeline: build → train → register specials → save.

    Parameters
    ----------
    config
        Tokenizer configuration (vocab size, output path, etc.).
    corpus_files
        Override for ``config.corpus_paths``.  Useful when the caller
        already has resolved file paths.

    Returns
    -------
    Tokenizer
        The trained tokenizer with all 49,152 tokens.
    """
    tokenizer, trainer = build_tokenizer_pipeline(config)

    files = corpus_files if corpus_files is not None else config.corpus_paths
    if not files:
        raise ValueError(
            "No corpus files provided.  Pass corpus_files or set "
            "config.corpus_paths before calling train_tokenizer()."
        )

    str_files = [str(p) for p in files]
    tokenizer.train(files=str_files, trainer=trainer)

    # Add 64 special tokens at IDs 49088-49151
    register_special_tokens(tokenizer)

    # Persist
    config.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = config.output_dir / config.tokenizer_filename
    tokenizer.save(str(output_path))

    return tokenizer
