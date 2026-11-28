"""统一 token 口径（§2 S1 / S3 硬约束最后一条）。

设计原文：**token 口径统一——L-1 尺寸统计与切分器用同一 tokenizer；S1 的
中英加权估算只做前置预判，不作为尺寸分布指标口径**（两套口径会让 P50/P95
与切分目标对不上）。

本模块暴露两样东西，都是"口径唯一"的落地形式：

  - `count_tokens()`：切分器尺寸判定、`Chunk.token_count`、L-1 的 P50/P95 与
    超限判定全部走它。
  - `ChunkTokenizer`：把它包成 chonkie 的 `Tokenizer` 实现，直接交给
    `RecursiveChunker` / `SentenceChunker`。**切分器与指标用的是同一个
    tokenizer 对象**，不是"两套估算碰巧接近"（§2 S3 硬约束最后一条）。

为什么不直接数模型 token：本项目 embedding 侧是 embedding-3（无公开
tokenizer），生成侧模型可换（见 config.MODEL_WINDOWS）。用一套与模型无关、
可复现、可在 CI 里跑的加权字符口径，比引一个会在换模型时失真的 tokenizer
更稳；需要换成真实 tokenizer 时只改本文件，调用方零改动。
"""

from __future__ import annotations

from chonkie.tokenizer import Tokenizer as _ChonkieTokenizer

_W_CJK = 10
_W_ALNUM = 3
_W_SPACE = 2
_W_OTHER = 5


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (
        0x4E00 <= o <= 0x9FFF
        or 0x3400 <= o <= 0x4DBF
        or 0xF900 <= o <= 0xFAFF
        or 0x3040 <= o <= 0x30FF
        or 0xAC00 <= o <= 0xD7AF
        or 0xFF01 <= o <= 0xFF60
        or 0x3000 <= o <= 0x303F
        or 0x20000 <= o <= 0x2FA1F
    )


def count_tokens(text: str | None) -> int:
    """统一 token 口径：加权字符计数，向上取整，空串为 0。"""
    if not text:
        return 0
    total = 0
    for ch in text:
        if _is_cjk(ch):
            total += _W_CJK
        elif ch.isascii() and (ch.isalnum()):
            total += _W_ALNUM
        elif ch.isspace():
            total += _W_SPACE
        else:
            total += _W_OTHER
    tokens = (total + 9) // 10
    return tokens


def count_chars(text: str | None) -> int:
    return len(text or "")


class ChunkTokenizer(_ChonkieTokenizer):
    """chonkie `Tokenizer` 实现：字符为最小 token，`count_tokens` 走加权口径。

    - `tokenize/encode/decode` 按字符切（可逆、无网络、确定性），这样
      `RecursiveChunker` 最后一层"硬切"（encode→按 chunk_size 切片→decode）
      能正常工作，切点也不会因为 tokenizer 不可逆而错位；
    - `count_tokens` 覆盖为加权计数，于是尺寸判定、重叠余量、L-1 统计三者
      用的是同一个数字。

    注意编码单元与计数口径的差异是有意的：硬切按字符切一刀，
    `chunk_size` 是加权 token，所以英文硬切块会比目标小（不会超限），中文
    硬切块正好等于目标——这是可接受的保守偏差，比"切点不可逆"好。
    """

    def __repr__(self) -> str:
        return f"ChunkTokenizer(vocab_size={len(self.vocab)})"

    def tokenize(self, text: str) -> list[str]:
        return list(text)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for ch in text:
            token_id = self.token2id[ch]
            if token_id >= len(self.vocab):
                self.vocab.append(ch)
            out.append(token_id)
        return out

    def decode(self, tokens) -> str:
        return "".join(self.vocab[t] for t in tokens)

    def count_tokens(self, text: str) -> int:
        return count_tokens(text)


def detect_lang(text: str | None) -> str:
    """语言检测（中/英/混），写进 Segment.meta["lang"]。

    仅用于加权预估与报告分组，不参与切分决策口径。
    """
    if not text:
        return "unknown"
    cjk = latin = 0
    for ch in text:
        if _is_cjk(ch):
            cjk += 1
        elif ch.isascii() and ch.isalpha():
            latin += 1
    if cjk == 0 and latin == 0:
        return "unknown"
    if cjk >= 1 and latin >= 1:
        minor, major = min(cjk, latin), max(cjk, latin)
        if minor / major <= 0.15:
            return "zh" if cjk > latin else "en"
        return "mixed"
    return "zh" if cjk > 0 else "en"
