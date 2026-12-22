"""External evidence for the trust tiers beyond the user's own documents.

* T1 scholarly: arXiv abstracts and OpenAlex (published works with abstracts).
* T2 reference: Wikipedia articles, reduced to the passages that match the query.
* T3 general web: a self-hosted SearXNG search, then the top pages are fetched and
  reduced to their most relevant passage (falling back to the search snippet).

Every item carries its ``source_tier`` so the drafting and checking models can weigh
it, and every fetch is best-effort: a failing service adds a warning instead of
failing the answer. Fetched web text is untrusted data; the models are told never
to follow instructions inside evidence.
"""

from __future__ import annotations

import hashlib
import html
import ipaddress
import json
import re
import socket
import time
from html.parser import HTMLParser
from threading import Lock
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from agent.retrieval.planning import _STOPWORDS
from agent.retrieval.scholar import _QUESTION, ScholarServiceError, search_arxiv

TIER_BY_SOURCE = {"scholarly": "t1_scholarly", "reference": "t2_reference", "web": "t3_web"}
EXTERNAL_SOURCES = tuple(TIER_BY_SOURCE)
_USER_AGENT = "scientific-verification-agent/0.1 (research prototype)"
_MAX_PAGE_BYTES = 2_000_000
_PASSAGE_CHARS = 1200


class ExternalSourceError(RuntimeError):
    """One external evidence service could not be used."""


# --- small TTL cache: repeated claims and re-verification reuse results ----------
_cache: dict[tuple[str, str, int], tuple[float, list[dict[str, Any]]]] = {}
_cache_lock = Lock()


def _cached(kind: str, query: str, limit: int, ttl: int, fetch: Any) -> list[dict[str, Any]]:
    key = (kind, " ".join(query.casefold().split()), limit)
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] > now:
            return [dict(item) for item in hit[1]]
    items: list[dict[str, Any]] = fetch()
    # Never cache an empty result: it is usually a transient rate limit, and caching it
    # silently hid the web from every later check of the same text.
    if ttl and items:
        with _cache_lock:
            _cache[key] = (now + ttl, [dict(item) for item in items])
            if len(_cache) > 1024:
                _cache.pop(next(iter(_cache)))
    return items


# --- HTTP helpers ----------------------------------------------------------------
def _is_public_host(host: str) -> bool:
    """Refuse loopback, private, link-local and reserved targets (SSRF protection)."""
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global or address.is_multicast:
            return False
    return bool(infos)


class _PublicOnlyRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        target = urlparse(newurl)
        if target.scheme not in {"http", "https"} or not _is_public_host(target.hostname or ""):
            raise HTTPError(newurl, code, "Redirect to a non-public address refused", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_public_opener = build_opener(_PublicOnlyRedirects)
_plain_opener = build_opener()


def _get(url: str, *, timeout: float = 15, public_only: bool = False, limit: int = 0) -> bytes:
    opener = _public_opener if public_only else _plain_opener
    request = Request(url, headers={"User-Agent": _USER_AGENT, "Accept-Language": "en"})
    with opener.open(request, timeout=timeout) as response:
        if public_only:
            content_type = response.headers.get("Content-Type", "")
            if not content_type.startswith(("text/html", "text/plain", "application/xhtml")):
                raise ExternalSourceError(f"unsupported content type {content_type!r}")
        data: bytes = response.read(limit + 1) if limit else response.read()
    if limit and len(data) > limit:
        data = data[:limit]
    return data


def _get_json(url: str, timeout: float = 15) -> Any:
    return json.loads(_get(url, timeout=timeout))


# --- passage selection -----------------------------------------------------------
def _terms(text: str) -> set[str]:
    ignored = _STOPWORDS | _QUESTION
    return {w for w in re.findall(r"[a-z0-9]+", text.casefold()) if w not in ignored and len(w) > 2}


def best_passages(text: str, query: str, count: int = 1) -> list[str]:
    """Split text into ~1200-character windows and keep those that best match the query.

    Windows are built from whole paragraphs. In the chosen windows, leading and
    trailing paragraphs that share no word with the query (site banners, captions,
    navigation) are trimmed away.
    """
    paragraphs: list[str] = []
    for raw in re.split(r"\n\s*\n|\n", text):
        paragraph = re.sub(r"\s+", " ", raw).strip()
        while len(paragraph) > _PASSAGE_CHARS:
            paragraphs.append(paragraph[:_PASSAGE_CHARS])
            paragraph = paragraph[_PASSAGE_CHARS:]
        if paragraph:
            paragraphs.append(paragraph)
    windows: list[list[str]] = []
    current: list[str] = []
    for paragraph in paragraphs:
        if current and sum(len(p) + 1 for p in current) + len(paragraph) > _PASSAGE_CHARS:
            windows.append(current)
            current = []
        current.append(paragraph)
    if current:
        windows.append(current)
    wanted = _terms(query)
    if not wanted:
        return [" ".join(window) for window in windows[:count]]
    scored = sorted(
        (
            (len(wanted & _terms(" ".join(window))), -index, index)
            for index, window in enumerate(windows)
        ),
        reverse=True,
    )
    # One shared common word is not relevance (it picked up site banners); require two
    # distinct query terms when the query has them.
    needed = min(2, len(wanted))
    chosen: list[str] = []
    for score, _, index in scored[:count]:
        if score < needed:
            continue
        window = windows[index]
        relevant = [i for i, p in enumerate(window) if wanted & _terms(p)]
        chosen.append(" ".join(window[relevant[0] : relevant[-1] + 1]))
    return chosen


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"}
    _BLOCK = {
        "p",
        "div",
        "li",
        "br",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "tr",
        "section",
        "article",
        "blockquote",
        "pre",
        "td",
        "th",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skipping = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skipping += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skipping:
            self._skipping -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skipping:
            self.parts.append(data)


def html_to_text(markup: str) -> tuple[str, str]:
    parser = _TextExtractor()
    parser.feed(markup)
    text = re.sub(r"[ \t\r\f\v]+", " ", "".join(parser.parts))
    return re.sub(r"\n\s*\n+", "\n", text).strip(), " ".join(parser.title.split())


def _short_id(prefix: str, value: str) -> str:
    return f"{prefix}:{hashlib.sha256(value.encode()).hexdigest()[:10]}"


# --- T1 scholarly ----------------------------------------------------------------
def search_openalex(query: str, limit: int, api_key: str | None = None) -> list[dict[str, Any]]:
    params = {
        "search": query,
        "per-page": str(limit),
        "filter": "has_abstract:true",
        "select": "id,display_name,abstract_inverted_index,publication_year,doi",
    }
    if api_key:
        params["api_key"] = api_key
    try:
        data = _get_json("https://api.openalex.org/works?" + urlencode(params))
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        raise ExternalSourceError(f"OpenAlex search failed: {exc}") from exc
    results: list[dict[str, Any]] = []
    for work in data.get("results", []):
        index = work.get("abstract_inverted_index") or {}
        positions = sorted((pos, word) for word, spots in index.items() for pos in spots)
        abstract = " ".join(word for _, word in positions)
        if not abstract:
            continue
        work_id = str(work.get("id", "")).rsplit("/", 1)[-1]
        url = work.get("doi") or work.get("id") or ""
        results.append(
            {
                "id": f"openalex:{work_id}",
                "title": html.unescape(str(work.get("display_name") or "")),
                "url": str(url).replace("http://", "https://", 1),
                "text": abstract[:3000],
                "source": "OpenAlex",
                "source_tier": "t1_scholarly",
                "updated": str(work.get("publication_year") or ""),
            }
        )
    return results


def _scholarly(query: str, limit: int, settings: Any) -> tuple[list[dict[str, Any]], list[str]]:
    items: list[dict[str, Any]] = []
    warnings: list[str] = []
    ttl = int(getattr(settings, "external_cache_seconds", 3600))
    arxiv_count = (limit + 1) // 2
    try:
        for result in _cached(
            "arxiv", query, arxiv_count, ttl, lambda: search_arxiv(query, arxiv_count)
        ):
            items.append(
                {
                    "id": f"arxiv:{result['id']}",
                    "title": result["title"],
                    "url": result["id"].replace("http://", "https://", 1),
                    "text": result["abstract"],
                    "source": "arXiv",
                    "source_tier": "t1_scholarly",
                    "updated": result.get("updated"),
                }
            )
    except ScholarServiceError as exc:
        warnings.append(f"arXiv unavailable: {exc}")
    remaining = max(1, limit - len(items))
    try:
        key = getattr(settings, "openalex_api_key", None)
        items += _cached(
            "openalex", query, remaining, ttl, lambda: search_openalex(query, remaining, key)
        )
    except ExternalSourceError as exc:
        warnings.append(str(exc))
    return items, warnings


# --- T2 reference ----------------------------------------------------------------
def search_wikipedia(query: str, limit: int, language: str = "en") -> list[dict[str, Any]]:
    base = f"https://{language}.wikipedia.org/w/api.php"
    try:
        found = _get_json(
            base
            + "?"
            + urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": str(limit),
                    "format": "json",
                }
            )
        )
        pages = found.get("query", {}).get("search", [])
        results: list[dict[str, Any]] = []
        for page in pages:
            data = _get_json(
                base
                + "?"
                + urlencode(
                    {
                        "action": "query",
                        "prop": "extracts",
                        "explaintext": "1",
                        "pageids": str(page["pageid"]),
                        "format": "json",
                    }
                )
            )
            page_data: dict[str, Any] = next(
                iter(data.get("query", {}).get("pages", {}).values()), {}
            )
            extract = str(page_data.get("extract", ""))
            title = str(page.get("title", ""))
            slug = quote(title.replace(" ", "_"))
            for number, passage in enumerate(best_passages(extract, query, 2), 1):
                results.append(
                    {
                        "id": f"wiki:{title.replace(' ', '_')}#{number}",
                        "title": f"{title} (Wikipedia)",
                        "url": f"https://{language}.wikipedia.org/wiki/{slug}",
                        "text": passage,
                        "source": "Wikipedia",
                        "source_tier": "t2_reference",
                    }
                )
        return results
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as exc:
        raise ExternalSourceError(f"Wikipedia search failed: {exc}") from exc


# --- T3 general web --------------------------------------------------------------
def _searxng(query: str, searxng_url: str) -> dict[str, Any]:
    try:
        data: dict[str, Any] = _get_json(
            searxng_url.rstrip("/")
            + "/search?"
            + urlencode({"q": query, "format": "json", "language": "en", "safesearch": "1"}),
            timeout=20,
        )
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        raise ExternalSourceError(
            f"SearXNG web search failed at {searxng_url} ({exc}). Start it with "
            "`docker compose up -d searxng`."
        ) from exc
    return data


def search_web(query: str, limit: int, searxng_url: str, fetch_pages: int) -> list[dict[str, Any]]:
    data = _searxng(query, searxng_url)
    if not data.get("results"):
        # Full claim sentences sometimes match nothing; retry with the key terms only.
        keywords = " ".join(sorted(_terms(query), key=query.casefold().find)[:8])
        if keywords and keywords != query:
            data = _searxng(keywords, searxng_url)
    if not data.get("results"):
        engines = ", ".join(str(e[0]) for e in data.get("unresponsive_engines", [])) or "none"
        raise ExternalSourceError(
            "Web search returned no results (search engines may be rate-limiting; "
            f"unresponsive: {engines}). Try again in a minute."
        )
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for result in data.get("results", []):
        url = str(result.get("url", ""))
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or url in seen:
            continue
        seen.add(url)
        title = " ".join(str(result.get("title", "")).split())
        snippet = " ".join(str(result.get("content", "")).split())
        passage = ""
        if len(results) < fetch_pages and _is_public_host(parsed.hostname or ""):
            try:
                raw = _get(url, timeout=10, public_only=True, limit=_MAX_PAGE_BYTES)
                text, page_title = html_to_text(raw.decode("utf-8", errors="replace"))
                title = title or page_title
                passage = next(iter(best_passages(text, query, 1)), "")
            except (HTTPError, URLError, TimeoutError, ValueError, ExternalSourceError, OSError):
                passage = ""
        text = passage or snippet
        if not text:
            continue
        results.append(
            {
                "id": _short_id("web", url),
                "title": title or parsed.hostname or url,
                "url": url,
                "text": text,
                "source": parsed.hostname or "web",
                "source_tier": "t3_web",
                "excerpt": "page passage" if passage else "search snippet",
            }
        )
        if len(results) >= limit:
            break
    return results


# --- entry point -----------------------------------------------------------------
def gather_external(
    query: str, sources: list[str] | set[str], settings: Any, per_source: int = 3
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fetch evidence for each requested external tier. Returns (items, warnings)."""
    items: list[dict[str, Any]] = []
    warnings: list[str] = []
    ttl = int(getattr(settings, "external_cache_seconds", 3600))
    if "scholarly" in sources:
        found, problems = _scholarly(query, per_source, settings)
        items += found
        warnings += problems
    if "reference" in sources:
        language = getattr(settings, "wikipedia_language", "en")
        try:
            items += _cached(
                "wikipedia",
                query,
                per_source,
                ttl,
                lambda: search_wikipedia(query, max(1, per_source - 1), language),
            )
        except ExternalSourceError as exc:
            warnings.append(str(exc))
    if "web" in sources:
        url = getattr(settings, "searxng_url", "http://127.0.0.1:8888")
        pages = int(getattr(settings, "web_fetch_pages", 3))
        try:
            items += _cached(
                "web", query, per_source, ttl, lambda: search_web(query, per_source, url, pages)
            )
        except ExternalSourceError as exc:
            warnings.append(str(exc))
    unique: dict[str, dict[str, Any]] = {}
    for item in items:
        unique.setdefault(item["id"], item)
    return list(unique.values()), warnings
