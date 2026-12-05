import time

from app.cache import TTLCache
from app.rag.answer import extract_citations, normalize_citations
from app.ratelimit import RateLimiter
from app.retrieval.bm25 import BM25Index, tokenize
from app.retrieval.search import Hit, rrf_fuse


def hit(id_: str, content: str = "", source: str = "p.md") -> Hit:
    return Hit(id_, source, f"https://x/{id_}", ["H"], content, 0.0)


# ---- tokenizer / BM25 -------------------------------------------------------------------
def test_tokenizer_keeps_identifier_and_splits_parts():
    toks = tokenize("response_model_exclude_unset and WebSocketDisconnect")
    assert "response_model_exclude_unset" in toks and "exclude" in toks and "unset" in toks
    assert "websocketdisconnect" in toks and "disconnect" in toks
    assert "and" not in toks  # stopword


def test_bm25_prefers_rare_identifier_over_common_words():
    docs = [
        hit("a", "an exception is raised when handling errors in the request " * 5),
        hit("b", "the WebSocketDisconnect exception is raised when a client leaves"),
        hit("c", "the request returns an exception handler response " * 4),
    ]
    top = BM25Index(docs).search("WebSocketDisconnect exception", k=3)
    assert top[0].id == "b"


def test_bm25_returns_nothing_for_unknown_terms():
    assert BM25Index([hit("a", "hello world")]).search("zzzz qqqq") == []


# ---- reciprocal rank fusion ----------------------------------------------------------------
def test_rrf_rewards_agreement_between_rankings():
    a, b, c = hit("a"), hit("b"), hit("c")
    fused = rrf_fuse([[a, b, c], [c, a]], k=3)
    assert [h.id for h in fused][:2] == ["a", "c"]  # in both lists beats a single high rank


def test_rrf_respects_k_and_dedupes():
    h = [hit(str(i)) for i in range(5)]
    fused = rrf_fuse([h, list(reversed(h))], k=2)
    assert len(fused) == 2 and len({x.id for x in fused}) == 2


# ---- citations ---------------------------------------------------------------------------------
def test_normalize_citation_variants():
    assert normalize_citations("Use it 【2】 and also [1, 3].") == "Use it [2] and also [1][3]."


def test_normalize_leaves_code_blocks_alone():
    text = "```python\nx = data[1, 2]\n```"
    assert normalize_citations(text) == text


def test_extract_citations_drops_invalid_and_ignores_code():
    text = "Do this [2] and that [9].\n```python\nvalue = items[1]\n```\nAlso [1]."
    cleaned, order = extract_citations(text, {1, 2, 3})
    assert order == [2, 1]
    assert "[9]" not in cleaned
    assert "items[1]" in cleaned  # not treated as a citation


# ---- cache and rate limiter ----------------------------------------------------------------
def test_cache_ttl_and_lru():
    c = TTLCache(max_items=2, ttl_seconds=0.05)
    c.put("a", 1)
    assert c.get("a") == 1
    time.sleep(0.07)
    assert c.get("a") is None
    c2 = TTLCache(max_items=2, ttl_seconds=60)
    c2.put("a", 1); c2.put("b", 2); c2.put("c", 3)
    assert c2.get("a") is None and c2.get("c") == 3


def test_rate_limiter_per_ip_and_global():
    rl = RateLimiter(per_ip_per_minute=2, global_per_day=3)
    assert rl.check("1.1.1.1") is None
    assert rl.check("1.1.1.1") is None
    assert rl.check("1.1.1.1") == "ip"
    assert rl.check("2.2.2.2") is None  # third allowed request overall
    assert rl.check("3.3.3.3") == "global"


def test_rate_limiter_cleanup_drops_stale_ips(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("app.ratelimit.time.time", lambda: clock[0])
    rl = RateLimiter(global_per_day=10**9)
    for i in range(5001):  # one request each from 5,001 different IPs
        rl.check(f"10.0.{i // 256}.{i % 256}")
    clock[0] += 120  # two minutes later every one of those windows is stale
    rl.check("9.9.9.9")  # crosses the 5,000 threshold and triggers the cleanup
    assert set(rl._hits) == {"9.9.9.9"}
