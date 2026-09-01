"""Agent-Reach 传输层（Agent-Reach工具接入技术方案 §2.4）。

3 个工具共用的外部调用客户端，按 mode 分发：
  - mode="exa" ：直连 Exa（https://api.exa.ai/search，x-api-key），零网关，
                 一期只覆盖 search；
  - mode="http"：POST {base}/v1/{action}（Agent-Reach 网关），预留；
  - mode="cli" ：本机直连平台 CLI（二期主路线，无网关）——
                 bili：bili-cli 子进程（详情/搜索，--json 稳定契约）；
                 search/fetch：有 Exa key 走官方 REST（api.exa.ai）；无 key
                 走 Exa 官方 MCP 端点（mcp.exa.ai，免费免key，本地+生产实测
                 可达；r.jina.ai 被 DNS 污染不可达）。

归一化结果契约（执行器只消费此形状）：

    {
      "action": "search|fetch|bili",
      "items":    [{"title","url","snippet","platform","published_at"}],
      "platform": str,
    }

错误语义：本层只负责调用 + 归一化，失败一律抛异常（httpx.TimeoutException /
RuntimeError 等）——由执行器（agent_reach_tools）catch 一切异常转错误
tool message（fail-open），绝不在此吞错。

超时红线（§2.4 F1）：http 调用只用 httpx.Timeout（抛 httpx.TimeoutException）；
cli 子进程超时用 asyncio.wait_for，但在本层捕获并转 RuntimeError——
TimeoutError 绝不上抛（其在检索侧会被判为基础设施错误，且违背 fail-open）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
from typing import Any
from urllib.parse import quote

import httpx

from omnibox_agent.core.config import AgentReachConfig

log = logging.getLogger(__name__)

EXA_SEARCH_URL = "https://api.exa.ai/search"
EXA_CONTENTS_URL = "https://api.exa.ai/contents"
# Exa 官方 MCP 端点：免费免key（实测本地+生产可达，README「自动配置，免费无需 Key」）
EXA_MCP_URL = "https://mcp.exa.ai/mcp"
# 高德 Web服务 POI 关键字搜索（需 Web服务类型 key，无免key通道）
AMAP_PLACE_TEXT_URL = "https://restapi.amap.com/v3/place/text"


class AgentReachClient:
    """Agent-Reach 外部能力客户端（按 mode 分发 action）。"""

    def __init__(self, cfg: AgentReachConfig) -> None:
        self.cfg = cfg

    def _timeout(self) -> httpx.Timeout:
        t = float(self.cfg.timeout_s)
        return httpx.Timeout(t, connect=min(t, 10.0))

    async def invoke(
        self,
        action: str,
        *,
        query: str | None = None,
        url: str | None = None,
        bvid: str | None = None,
        count: int | None = None,
        platform: str | None = None,
        city: str | None = None,
    ) -> dict:
        """执行一次外部调用并归一化结果。失败抛异常（执行器侧收敛）。"""
        if action == "amap":
            # 高德 POI：直连高德 REST，与 mode 正交（有 key 才暴露，见工具层）
            return await self._amap_poi(query or "", city, count)
        mode = (self.cfg.mode or "").strip().lower()
        if mode == "exa":
            if action != "search":
                # exa 模式工具可见性只含 search（§2.3），正常流程走不到这里
                raise RuntimeError(
                    f"agent_reach exa mode does not support action={action}")
            return await self._exa_search(query or "", count)
        if mode == "http":
            return await self._http_gateway(
                action, query=query, url=url, bvid=bvid,
                count=count, platform=platform)
        if mode == "cli":
            return await self._cli_direct(
                action, query=query, url=url, bvid=bvid,
                count=count, platform=platform)
        raise RuntimeError(f"agent_reach not configured (mode={mode or '空'})")

    # ── mode=exa：直连 Exa（一期） ────────────────────────────────────

    async def _exa_search(self, query: str, count: int | None) -> dict:
        """Exa 全网语义搜索 → 归一化 items。"""
        body = {
            "query": query,
            "numResults": int(count or self.cfg.max_results),
            "type": "auto",
            "contents": {"text": {"maxCharacters": self.cfg.result_max_chars}},
        }
        headers = {
            "x-api-key": self.cfg.api_key,
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self._timeout()) as client:
            resp = await client.post(EXA_SEARCH_URL, json=body, headers=headers)
        if resp.status_code != 200:
            # 错误消息不含 api_key（凭据红线，§2.10）
            raise RuntimeError(
                f"Exa search error {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        items = []
        for r in (data.get("results") or []):
            if not isinstance(r, dict):
                continue
            items.append({
                "title": str(r.get("title") or "").strip(),
                "url": str(r.get("url") or "").strip(),
                "snippet": str(r.get("text") or "").strip(),
                "platform": "web",
                "published_at": str(r.get("publishedDate") or ""),
            })
        return {"action": "search", "items": items, "platform": "web"}

    # ── 高德 POI：直连高德 REST（与 mode 正交） ───────────────────────

    async def _amap_poi(self, query: str, city: str | None,
                        count: int | None) -> dict:
        """高德 place/text POI 关键字搜索 → 归一化 items。

        extensions=all 带出营业时间等 biz_ext；有坐标时构造
        uri.amap.com marker 链接作为位置出处（免key、可点击）。
        """
        if not query:
            raise RuntimeError("amap search 缺少 query")
        if not (self.cfg.amap_key or "").strip():
            raise RuntimeError("amap search 需要 AGENT_REACH_AMAP_KEY（无免key通道）")
        params = {
            "key": self.cfg.amap_key,
            "keywords": query,
            "offset": str(max(1, int(count or self.cfg.max_results))),
            "page": "1",
            "extensions": "all",
            "output": "json",
        }
        if city:
            params["city"] = city
        async with httpx.AsyncClient(timeout=self._timeout()) as client:
            resp = await client.get(AMAP_PLACE_TEXT_URL, params=params)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Amap POI error {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        if str(data.get("status")) != "1":
            # info/infocode 为高德错误描述（响应体不回显 key，凭据安全）
            raise RuntimeError(
                f"Amap POI 返回失败 infocode={data.get('infocode')}: "
                f"{str(data.get('info'))[:120]}")
        items = []
        for p in (data.get("pois") or []):
            if not isinstance(p, dict):
                continue
            items.append(_normalize_amap_poi(p))
        return {"action": "amap", "items": items, "platform": "amap"}

    # ── mode=http：Agent-Reach 网关（二期） ───────────────────────────

    async def _http_gateway(
        self,
        action: str,
        *,
        query: str | None,
        url: str | None,
        bvid: str | None,
        count: int | None,
        platform: str | None,
    ) -> dict:
        base = (self.cfg.base_url or "").rstrip("/")
        if not base:
            raise RuntimeError("agent_reach http mode missing base_url")
        payload: dict = {}
        if query:
            payload["query"] = query
        if url:
            payload["url"] = url
        if bvid:
            payload["bvid"] = bvid
        if count:
            payload["count"] = int(count)
        if platform:
            payload["platform"] = platform
        async with httpx.AsyncClient(timeout=self._timeout()) as client:
            resp = await client.post(f"{base}/v1/{action}", json=payload)
        if resp.status_code != 200:
            raise RuntimeError(
                f"agent_reach gateway error {resp.status_code}: "
                f"{resp.text[:200]}")
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("agent_reach gateway returned non-object body")
        # 网关响应按归一化契约透传（缺字段补默认）
        return {
            "action": action,
            "items": list(data.get("items") or []),
            "platform": str(data.get("platform") or ""),
        }

    # ── mode=cli：本机直连平台 CLI（二期主路线，无网关） ──────────────

    async def _cli_direct(
        self,
        action: str,
        *,
        query: str | None,
        url: str | None,
        bvid: str | None,
        count: int | None,
        platform: str | None,
    ) -> dict:
        if action == "search":
            if (self.cfg.api_key or "").strip():
                return await self._exa_search(query or "", count)
            return await self._mcp_search(query or "", count)
        if action == "bili":
            return await self._cli_bili(
                url=url, bvid=bvid, query=query, count=count)
        if action == "fetch":
            # r.jina.ai 在国内网络被 DNS 污染（本地/生产实测均不可达）；
            # 有 Exa key 走 Contents API，无 key 走 Exa 官方 MCP 免key端点
            if (self.cfg.api_key or "").strip():
                return await self._fetch_exa(url or "")
            return await self._mcp_fetch(url or "")
        raise RuntimeError(f"agent_reach cli mode does not support action={action}")

    async def _run_cli(self, argv: list[str]) -> str:
        """执行 CLI 子进程并返回 stdout。失败/超时一律抛 RuntimeError。

        超时用 asyncio.wait_for 但在本层转 RuntimeError（F1：TimeoutError
        绝不上抛）；超时后 kill 子进程避免泄漏。
        """
        if not shutil.which(argv[0]):
            raise RuntimeError(f"CLI 不可用：{argv[0]} 不在 PATH（未安装或路径未配置）")
        proc = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(), timeout=float(self.cfg.timeout_s))
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise RuntimeError(
                f"CLI 超时（{argv[0]}，>{self.cfg.timeout_s}s）") from None
        if proc.returncode != 0:
            detail = (err or out or b"").decode("utf-8", "replace").strip()
            raise RuntimeError(
                f"CLI 退出码 {proc.returncode}（{argv[0]}）：{detail[:200]}")
        return (out or b"").decode("utf-8", "replace")

    async def _cli_bili(
        self, *, url: str | None, bvid: str | None,
        query: str | None, count: int | None,
    ) -> dict:
        """bili 动作：详情（url/bvid）与同主题搜索（query）可并要，结果合并。"""
        n = int(count or self.cfg.max_results)
        jobs = []
        if url or bvid:
            jobs.append(self._cli_bili_detail(url or bvid or ""))
        if query:
            jobs.append(self._cli_bili_search(query, n))
        if not jobs:
            raise RuntimeError("bili 动作缺少目标（url/bvid/query 均空）")
        results = await asyncio.gather(*jobs)
        items: list[dict] = []
        for r in results:
            items.extend(r.get("items") or [])
        return {"action": "bili", "items": items, "platform": "bilibili"}

    async def _cli_bili_detail(self, target: str) -> dict:
        """bili video <BV|url> --json → 单条视频详情（payloads.normalize_video_command_payload）。"""
        out = await self._run_cli([self.cfg.bili_bin, "video", target, "--json"])
        data = _unwrap_bili(json.loads(out))
        video = data.get("video") or {} if isinstance(data, dict) else {}
        if not video:
            raise RuntimeError(f"bili video 未返回视频信息（{target}）")
        owner = video.get("owner") or {}
        stats = video.get("stats") or {}
        stat_bits = [f"{k} {v}" for k, v in stats.items() if v not in (None, "", 0)]
        snippet = " · ".join(
            b for b in [
                f"UP主：{owner.get('name') or '（未知）'}",
                f"时长：{video.get('duration') or ''}",
                str(video.get("description") or "").strip()[:200],
                " ".join(stat_bits),
            ] if b)
        return {"items": [{
            "title": str(video.get("title") or ""),
            "url": str(video.get("url") or ""),
            "snippet": snippet,
            "platform": "bilibili",
            "published_at": "",
        }]}

    async def _cli_bili_search(self, query: str, n: int) -> dict:
        """bili search <kw> --max N --json → 视频列表（payloads.normalize_search_video）。"""
        out = await self._run_cli([
            self.cfg.bili_bin, "search", query,
            "--type", "video", "--max", str(max(1, n)), "--json"])
        rows = _unwrap_bili(json.loads(out))
        items = []
        for row in (rows if isinstance(rows, list) else []):
            if not isinstance(row, dict):
                continue
            bv = str(row.get("bvid") or "")
            items.append({
                "title": str(row.get("title") or ""),
                "url": f"https://www.bilibili.com/video/{bv}" if bv else "",
                "snippet": f"UP主：{row.get('author') or ''} · "
                           f"播放 {row.get('play', '')} · 时长 {row.get('duration') or ''}",
                "platform": "bilibili",
                "published_at": "",
            })
        return {"items": items}

    async def _fetch_exa(self, url: str) -> dict:
        """Exa Contents API 按 URL 读正文（生产实测可达；失败抛异常）。"""
        if not url:
            raise RuntimeError("fetch 缺少 url")
        if not (self.cfg.api_key or "").strip():
            raise RuntimeError("cli 模式的 fetch 依赖 Exa（AGENT_REACH_API_KEY 未配置）")
        body = {
            "urls": [url],
            "text": {"maxCharacters": max(500, int(self.cfg.max_total_chars))},
            "livecrawl": "fallback",
        }
        headers = {
            "x-api-key": self.cfg.api_key,
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self._timeout()) as client:
            resp = await client.post(EXA_CONTENTS_URL, json=body, headers=headers)
        if resp.status_code != 200:
            # 错误消息不含 api_key（凭据红线，§2.10）
            raise RuntimeError(
                f"Exa contents error {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        results = data.get("results") or []
        first = results[0] if results and isinstance(results[0], dict) else {}
        text = str(first.get("text") or "").strip()
        return {"action": "fetch",
                "items": [{"title": str(first.get("title") or ""),
                           "url": url, "snippet": text, "platform": "web",
                           "published_at": str(first.get("publishedDate") or "")}],
                "platform": "web"}


    async def _mcp_call(self, tool_name: str, arguments: dict) -> str:
        """Exa 官方 MCP 端点 tools/call（免费免key），返回首条 text 内容。

        响应为 SSE 流（`event: message` + `data: {jsonrpc...}`），解析出
        result.content[0].text。免key 端点比付费 REST 慢（实测 fetch ~12s），
        超时下限抬到 20s。
        """
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments}}
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        t = max(float(self.cfg.timeout_s), 20.0)
        async with httpx.AsyncClient(
                timeout=httpx.Timeout(t, connect=min(t, 10.0))) as client:
            resp = await client.post(EXA_MCP_URL, json=body, headers=headers)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Exa MCP error {resp.status_code}: {resp.text[:200]}")
        data = _parse_sse_jsonrpc(resp.text)
        if "error" in data:
            raise RuntimeError(f"Exa MCP error: {str(data['error'])[:200]}")
        content = (data.get("result") or {}).get("content") or []
        text = str(content[0].get("text") or "") if content else ""
        if not text.strip():
            raise RuntimeError("Exa MCP 返回空内容")
        return text

    async def _mcp_search(self, query: str, count: int | None) -> dict:
        """web_search_exa（免key）→ 解析文本块为归一化 items。"""
        if not query:
            raise RuntimeError("search 缺少 query")
        text = await self._mcp_call("web_search_exa", {
            "query": query,
            "numResults": int(count or self.cfg.max_results),
        })
        items = _parse_mcp_search_text(text, self.cfg.result_max_chars)
        return {"action": "search", "items": items, "platform": "web"}

    async def _mcp_fetch(self, url: str) -> dict:
        """web_fetch_exa（免key）读 URL 正文 → 归一化 items。"""
        if not url:
            raise RuntimeError("fetch 缺少 url")
        text = await self._mcp_call("web_fetch_exa", {
            "urls": [url],
            "maxCharacters": max(500, int(self.cfg.max_total_chars)),
        })
        title, body = _parse_mcp_fetch_text(text)
        return {"action": "fetch",
                "items": [{"title": title, "url": url, "snippet": body,
                           "platform": "web", "published_at": ""}],
                "platform": "web"}


def _normalize_amap_poi(p: dict) -> dict:
    """高德 POI → 归一化 item：结构化位置信息进 snippet，坐标造
    uri.amap.com marker 链接作可点击出处。高德空值常以字符串 "[]" 占位。"""
    name = str(p.get("name") or "").strip()
    location = str(p.get("location") or "").strip()   # "lng,lat"
    biz = p.get("biz_ext") if isinstance(p.get("biz_ext"), dict) else {}
    bits: list[str] = []
    address = str(p.get("address") or "").strip()
    if address and address != "[]":
        bits.append(f"地址：{address}")
    area = " ".join(str(p.get(k) or "") for k in ("pname", "cityname", "adname"))
    area = " ".join(area.split())
    if area:
        bits.append(f"区域：{area}")
    ba = str(p.get("business_area") or "").strip()
    if ba and ba != "[]":
        bits.append(f"商圈：{ba}")
    tel = str(p.get("tel") or "").strip()
    if tel and tel != "[]":
        bits.append(f"电话：{tel}")
    opentime = str(biz.get("opentime") or p.get("opentime") or "").strip()
    if opentime and opentime != "[]":
        bits.append(f"营业时间：{opentime}")
    ptype = str(p.get("type") or "").strip()
    if ptype:
        bits.append(f"类别：{ptype}")
    url = ""
    if location and "," in location:
        url = (f"https://uri.amap.com/marker?position={location}"
               f"&name={quote(name)}")
    return {"title": name, "url": url, "snippet": "；".join(bits),
            "platform": "amap", "published_at": ""}


def _parse_sse_jsonrpc(raw: str) -> dict:
    """SSE 响应 → 首个 data: 行的 JSON-RPC 对象（无可用数据抛 RuntimeError）。"""
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload:
            continue
        try:
            data = json.loads(payload)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    raise RuntimeError("Exa MCP 响应无可解析数据")


def _parse_mcp_search_text(text: str, snippet_chars: int) -> list[dict]:
    """web_search_exa 文本（`Title:/URL:/.../---` 分块）→ 归一化 items。"""
    items: list[dict] = []
    for block in re.split(r"\n-{3,}\n", text or ""):
        title, url, published = "", "", ""
        body_lines: list[str] = []
        for line in block.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith("Title:") and not title:
                title = s[len("Title:"):].strip()
            elif s.startswith("URL:") and not url:
                url = s[len("URL:"):].strip()
            elif s.startswith("Published:"):
                v = s[len("Published:"):].strip()
                published = "" if v.upper() in ("", "N/A") else v
            elif s.startswith(("Author:", "Highlights:")):
                continue
            else:
                body_lines.append(s)
        if not title and not url:
            continue
        snippet = " ".join(body_lines)
        if snippet_chars > 0 and len(snippet) > snippet_chars:
            snippet = snippet[:snippet_chars]
        items.append({"title": title, "url": url, "snippet": snippet,
                      "platform": "web", "published_at": published})
    return items


def _parse_mcp_fetch_text(text: str) -> tuple[str, str]:
    """web_fetch_exa 文本（开头 `# 标题` / `URL: ...`）→ (title, body)。"""
    lines = (text or "").splitlines()
    title = ""
    start = 0
    for i, line in enumerate(lines[:6]):
        s = line.strip()
        if s.startswith("# ") and not title:
            title = s[2:].strip()
            start = i + 1
            continue
        if s.startswith("URL:") and i < 3:
            start = i + 1
            continue
        if title or s:
            break
    return title, "\n".join(lines[start:]).strip()


def _is_bilibili_target(url: str | None, platform: str | None) -> bool:
    p = str(platform or "").strip().lower()
    if p in ("bilibili", "bili", "b站"):
        return True
    u = str(url or "").lower()
    return "bilibili.com" in u or "b23.tv" in u


def _unwrap_bili(data: Any) -> Any:
    """剥 bili-cli 结构化输出外层信封 {"ok","schema_version","data"} → data。

    ok=false → 抛 RuntimeError（执行器转错误 tool message）；
    无信封的裸 payload 原样透传（兼容旧版/测试 mock）。
    """
    if isinstance(data, dict) and "data" in data:
        if data.get("ok") is False:
            raise RuntimeError(f"bili CLI 返回失败：{str(data)[:200]}")
        return data.get("data")
    return data
