"""切片与向量化重做（docs/rag-slice-index-redesign.md）。

    S1 归一化 → S2 结构化 → S3 切分 → S4 上下文增强 → S5 向量化

分层与依赖方向（严格单向，禁止反向 import）：
    types       数据契约（无依赖）
    tokenizer   统一 token 口径（无依赖）
    normalize   S1（依赖 tokenizer / media）
    structure   S2（无业务依赖）
    splitter    S3（依赖 tokenizer / types；chanks 可选）
    contextualize S4（依赖 tokenizer / types）
    media       媒体专项（依赖 types）
    indexer     S5 写入编排（依赖 types / errors；embed_fn 与 store 由调用方注入）
    pipeline    编排 S1→S4
    metrics     L-1 指标（纯函数）

迁移状态：§5 第 1 步——模块与单测就绪，**尚未接线到 ingestion**（默认
`CHUNKING_ENABLED=false`）。接线顺序见文档 §5 四步，不可跳步。
"""

from omnibox_agent.chunking.pipeline import build_chunks
from omnibox_agent.chunking.types import (
    CHUNK_ALGO_VERSION,
    Chunk,
    ChunkBuildResult,
    DraftChunk,
    Section,
    Segment,
)

__all__ = [
    "CHUNK_ALGO_VERSION",
    "Chunk",
    "ChunkBuildResult",
    "DraftChunk",
    "Section",
    "Segment",
    "build_chunks",
]
