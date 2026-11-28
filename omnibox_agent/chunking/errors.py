"""chunking 异常树（§8.3：Onyx `OnyxError` 统一异常模型 + typed 传播）。

禁止裸 `Exception` 穿透五段管线（haystack typed pipeline 约束）。异常分类
决定失败终态：可重试的进重试队列，不可重试的直接 failed 并留原因。
"""

from __future__ import annotations


class ChunkingError(Exception):
    """chunking 管线异常基类。

    Attributes:
        retryable: 是否值得重试（embedding 429/超时 = True；维度不符 = False）。
        reason: 落 ingest_status 的短原因串（可查、可统计）。
    """

    retryable = False
    reason = "chunking_error"

    def __init__(self, message: str = "", *, reason: str | None = None) -> None:
        super().__init__(message or self.reason)
        if reason:
            self.reason = reason


class EmbedError(ChunkingError):
    """embedding 调用失败（网络/限流/返回条数不符）。"""

    retryable = True
    reason = "embed_failed"


class DimensionMismatchError(ChunkingError):
    """向量维度与 index_version 声明不一致——静默混维是必须拒绝的写入。"""

    retryable = False
    reason = "dim_mismatch"


class IndexWriteError(ChunkingError):
    """向量库写入失败（Chroma upsert/磁盘满）。"""

    retryable = True
    reason = "index_write_failed"


class MediaParseRejected(ChunkingError):
    """媒体解析结果不可入库（空白/重复/截断）——不重试，原因留档。"""

    retryable = False
    reason = "media_rejected"
