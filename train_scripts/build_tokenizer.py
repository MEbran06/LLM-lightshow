#!/usr/bin/env python3
"""
Builds a fixed SentencePiece tokenizer for symbolic LED control LLM.

Produces:
  - tokenizer.model
  - tokenizer.vocab
Tokens:
  <unk>, <FRAME>, HIGH, LOW, <SEP>, <EOT>, 0, 1
"""

import sentencepiece as spm
from pathlib import Path

# === Fixed symbolic vocabulary ===
TOKENS = ["<unk>", "<FRAME>", "HIGH", "LOW", "<SEP>", "<EOT>", "0", "1"]

# Create a dummy corpus (SentencePiece needs one)
corpus = Path("tiny_corpus.txt")
corpus.write_text(" ".join(TOKENS) + "\n")

# === Train tokenizer ===
spm.SentencePieceTrainer.train(
    input=str(corpus),
    model_prefix="tokenizer",
    vocab_size=len(TOKENS)+1,
    model_type="unigram",  # simplest model, consistent with firmware parser
    user_defined_symbols=TOKENS[1:],  # all except <unk>
    bos_id=-1,     # disable <s>
    eos_id=-1,     # disable </s>
    pad_id=-1,     # disable PAD
    unk_id=0,      # keep <unk> as 0
    split_by_whitespace=True,
    remove_extra_whitespaces=False,
    hard_vocab_limit=False,
    byte_fallback=False,
)

print("✅ Built fixed SentencePiece tokenizer")
print("Files generated: tokenizer.model, tokenizer.vocab")

# === Verify mapping ===
sp = spm.SentencePieceProcessor()
sp.load("tokenizer.model")
print("\nToken map:")
for i in range(sp.get_piece_size()):
    print(f"{i:2d}: {sp.id_to_piece(i)}")
