#!/usr/bin/env python3
"""
Cross-language anti-repost & originality pre-flight auditor for polyglot-rewriter.

Layer A (zero-dependency, always runs):
  - Original media URL leak check (e.g., pbs.twimg.com, video.twimg.com, shared URLs)
  - Translation / repost header attribution check
  - Hybrid splice check (short intro + --- + long translated body)
  - Heading skeleton ratio & structure check
  - Numeric & proper-entity fingerprint overlap check

Layer B (optional cross-language semantic vector comparison):
  - Backends: fastembed (local ONNX, free), ollama (local bge-m3, free),
    sentence-transformers (local, free), gemini (API, opt-in)
  - Document-level cross-language cosine similarity
  - Chunk-level MaxSim matrix + high-risk paragraph localization
  - Structural order monotonicity (Spearman rho of best-match indices)
  - Optional empirical calibration (--calibrate) against redline/greenline pairs

Usage:
    python3 repost_audit.py --source orig_en.md --target draft_zh.md [--backend auto] [--report audit.md]
"""

import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Default thresholds (for multilingual-e5 / mpnet / bge-m3 style normalized embeddings)
# Users can override or calibrate empirically via --calibrate.
DEFAULT_THRESHOLDS = {
    "max_high_match_ratio": 0.35,  # Fraction of target chunks matching a source chunk >= chunk_sim_warn
    "chunk_sim_warn": 0.78,        # Chunk cosine threshold to flag a near-mirror paragraph
    "chunk_sim_high": 0.84,        # Chunk cosine threshold to flag a direct translation paragraph
    "doc_sim_warn": 0.84,          # Whole-doc cosine warning threshold
    "max_spearman_rho": 0.55,      # Structural order monotonicity threshold (when >=4 chunks match)
    "max_entity_overlap": 0.65,    # Shared numeric/entity fingerprint overlap threshold
    "max_consecutive_hot": 3,      # Max consecutive high-match paragraphs before failing
}

REPOST_HEADER_PATTERNS = [
    re.compile(r"^\s*(?:文\s*/|作者\s*[:：]|原作者\s*[:：]).{0,80}(?:原文|译自|翻译|@)", re.MULTILINE),
    re.compile(r"^\s*(?:全文)?(?:翻译自|译自|转译自|编译自)\s*[:：]?", re.MULTILINE),
    re.compile(r"\[\s*(?:英文原文|原文链接|查看原文|原帖)\s*\]\(https?://", re.IGNORECASE),
    re.compile(r"^\s*>\s*[^>\n]{0,80}(?:于\s*20\d{2}\s*年|发表|发布).{0,60}\[?(?:英文原文|原文)", re.MULTILINE),
]

SOURCE_MEDIA_HOST_RE = re.compile(
    r"https?://(?:pbs\.twimg\.com|video\.twimg\.com|ton\.twimg\.com|abs\.twimg\.com)/\S+",
    re.IGNORECASE,
)

URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\((https?://[^)\s]+)\)")
HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
LATIN_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9_-]{2,}|@[A-Za-z0-9_]{2,})\b")

STOP_ENTITIES = {
    "the", "and", "for", "that", "this", "with", "from", "you", "your", "are", "was",
    "were", "have", "has", "had", "not", "but", "what", "when", "where", "how", "why",
    "who", "can", "will", "just", "more", "most", "some", "many", "into", "about",
    "they", "their", "them", "then", "than", "here", "there", "also", "only", "very",
    "much", "even", "still", "every", "first", "second", "third", "one", "two", "three",
    "http", "https", "www", "com", "org", "net", "jpg", "png", "mp4", "gif",
}


def strip_markdown_for_embedding(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)
    text = re.sub(r"(?m)^\s*[-*+>]\s+", "", text)
    text = re.sub(r"[*_~`]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_chunks(text: str, min_chars: int = 40) -> List[Dict[str, Any]]:
    """Split markdown into logical paragraph/section chunks with line numbers."""
    lines = text.splitlines()
    chunks: List[Dict[str, Any]] = []
    buf: List[str] = []
    start_line = 1
    current_heading = ""

    def flush(end_line: int) -> None:
        nonlocal buf
        raw = "\n".join(buf).strip()
        buf = []
        if not raw:
            return
        if re.fullmatch(r"[-*_]{3,}", raw):
            return
        clean = strip_markdown_for_embedding(raw)
        if len(clean) < min_chars:
            # Merge short fragments (like short headings or lead-ins) into previous or keep if substantial
            if chunks and len(clean) >= 12 and not raw.startswith("#"):
                chunks[-1]["raw"] += "\n\n" + raw
                chunks[-1]["clean"] += " " + clean
                chunks[-1]["end_line"] = end_line
            return
        chunks.append(
            {
                "index": len(chunks),
                "heading": current_heading,
                "start_line": start_line,
                "end_line": end_line,
                "raw": raw,
                "clean": clean,
                "preview": clean[:90] + ("…" if len(clean) > 90 else ""),
            }
        )

    in_code = False
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            buf.append(line)
            continue
        if in_code:
            buf.append(line)
            continue
        m = HEADING_RE.match(line)
        if m:
            flush(lineno - 1)
            current_heading = m.group(2).strip()
            start_line = lineno + 1
            continue
        if not stripped:
            flush(lineno - 1)
            start_line = lineno + 1
        else:
            if not buf:
                start_line = lineno
            buf.append(line)
    flush(len(lines))
    return chunks


def extract_headings(text: str) -> List[Tuple[int, str]]:
    out: List[Tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        m = HEADING_RE.match(line)
        if m:
            out.append((lineno, m.group(2).strip()))
    return out


def extract_media_urls(text: str) -> List[Tuple[int, str]]:
    found: List[Tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for m in SOURCE_MEDIA_HOST_RE.finditer(line):
            found.append((lineno, m.group(0).rstrip(").,]\"'")))
    return found


def extract_all_urls(text: str) -> set:
    return {u.rstrip(").,]\"'") for u in URL_RE.findall(text)}


def extract_fingerprints(text: str) -> Tuple[set, set]:
    clean = strip_markdown_for_embedding(text)
    nums = {n.replace(",", "") for n in NUM_RE.findall(clean) if len(n) >= 2 or n.endswith("%")}
    # Remove trivial small list numbers like 1, 2, 3, 4, 5
    nums = {n for n in nums if n not in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}}
    entities = {
        e.lower()
        for e in LATIN_ENTITY_RE.findall(clean)
        if e.lower() not in STOP_ENTITIES and not e.isdigit()
    }
    return nums, entities


def check_hybrid_splice(target_text: str) -> Optional[Dict[str, Any]]:
    """Detect 'short personal intro + --- + long translated body' splice pattern."""
    lines = target_text.splitlines()
    total_chars = max(len(target_text.strip()), 1)
    char_pos = 0
    for lineno, line in enumerate(lines, start=1):
        char_pos += len(line) + 1
        if re.fullmatch(r"\s*[-*_]{3,}\s*", line):
            before_ratio = char_pos / total_chars
            after_text = "\n".join(lines[lineno:])
            if 0.05 <= before_ratio <= 0.40:
                # Check if right after the divider there is an attribution quote or translated header
                first_after = "\n".join(lines[lineno : lineno + 6])
                has_attr = any(p.search(first_after) for p in REPOST_HEADER_PATTERNS)
                if has_attr or len(after_text) > 1500:
                    return {
                        "line": lineno,
                        "before_ratio": round(before_ratio, 3),
                        "after_ratio": round(1.0 - before_ratio, 3),
                        "has_attribution_after_divider": has_attr,
                    }
    return None


def run_layer_a(source_text: str, target_text: str, thresholds: Dict[str, float]) -> Dict[str, Any]:
    issues: List[Dict[str, Any]] = []

    # 1. Original media URL leaks
    media_leaks = extract_media_urls(target_text)
    if media_leaks:
        issues.append(
            {
                "severity": "FAIL",
                "code": "SOURCE_MEDIA_LEAK",
                "message": f"检测到 {len(media_leaks)} 处源平台图片/动图外链（twimg），极易触发视觉/URL 同源搬运判定。",
                "details": [{"line": ln, "url": url} for ln, url in media_leaks],
            }
        )

    # 2. Shared non-reference URLs
    src_urls = extract_all_urls(source_text)
    tgt_urls = extract_all_urls(target_text)
    shared_urls = sorted(src_urls & tgt_urls)
    if shared_urls:
        issues.append(
            {
                "severity": "WARN",
                "code": "SHARED_SOURCE_URLS",
                "message": f"成品保留了 {len(shared_urls)} 条与原文完全相同的外链，请确认是否为必要公开参考资料而非搬运内嵌链接。",
                "details": shared_urls[:10],
            }
        )

    # 3. Repost / translation header attribution (check first 35 lines)
    head_block = "\n".join(target_text.splitlines()[:35])
    header_hits: List[str] = []
    for pat in REPOST_HEADER_PATTERNS:
        for m in pat.finditer(head_block):
            header_hits.append(m.group(0).strip())
    if header_hits:
        issues.append(
            {
                "severity": "FAIL",
                "code": "REPOST_ATTRIBUTION_HEADER",
                "message": "文首检测到典型的“译自/原作者署名/英文原文”搬运格式，若用于原创分成平台会直接被归类为非原创。",
                "details": header_hits[:5],
            }
        )

    # 4. Hybrid splice check
    splice = check_hybrid_splice(target_text)
    if splice and splice["has_attribution_after_divider"]:
        issues.append(
            {
                "severity": "FAIL",
                "code": "HYBRID_SPLICE_PATTERN",
                "message": (
                    f"第 {splice['line']} 行检测到“前 {int(splice['before_ratio']*100)}% 导读 + 分割线 + "
                    f"后 {int(splice['after_ratio']*100)}% 原文翻译”拼盘结构，原创审核仍会判主体搬运。"
                ),
                "details": splice,
            }
        )
    elif splice:
        issues.append(
            {
                "severity": "WARN",
                "code": "POTENTIAL_SPLICE_DIVIDER",
                "message": f"第 {splice['line']} 行存在前段分割线（前 {int(splice['before_ratio']*100)}%），请确认后段并非全文直译拼盘。",
                "details": splice,
            }
        )

    # 5. Heading count skeleton comparison
    src_headings = extract_headings(source_text)
    tgt_headings = extract_headings(target_text)
    heading_ratio = (
        min(len(src_headings), len(tgt_headings)) / max(len(src_headings), len(tgt_headings), 1)
        if src_headings and tgt_headings
        else 0.0
    )
    if len(src_headings) >= 5 and abs(len(src_headings) - len(tgt_headings)) <= 1:
        issues.append(
            {
                "severity": "WARN",
                "code": "HEADING_COUNT_MIRROR",
                "message": f"小标题数量与原文高度接近（原文 {len(src_headings)} 个 vs 成品 {len(tgt_headings)} 个），存在沿用原大纲风险。",
                "details": {"source_headings": len(src_headings), "target_headings": len(tgt_headings)},
            }
        )

    # 6. Numeric & Latin entity fingerprint overlap
    src_nums, src_ents = extract_fingerprints(source_text)
    tgt_nums, tgt_ents = extract_fingerprints(target_text)
    shared_nums = sorted(src_nums & tgt_nums)
    shared_ents = sorted(src_ents & tgt_ents)
    num_overlap = len(shared_nums) / max(len(src_nums), 1) if src_nums else 0.0
    ent_overlap = len(shared_ents) / max(len(src_ents), 1) if src_ents else 0.0
    combined_src = src_nums | src_ents
    combined_shared = (src_nums & tgt_nums) | (src_ents & tgt_ents)
    fingerprint_overlap = len(combined_shared) / max(len(combined_src), 1) if combined_src else 0.0
    if len(combined_src) >= 5 and fingerprint_overlap >= thresholds["max_entity_overlap"]:
        issues.append(
            {
                "severity": "WARN",
                "code": "HIGH_ENTITY_OVERLAP",
                "message": f"数字与专有实体指纹重合率偏高（{fingerprint_overlap:.1%}），建议补充独立数据或替换部分案例。",
                "details": {"shared_numbers": shared_nums[:15], "shared_entities": shared_ents[:15]},
            }
        )

    return {
        "source_headings": len(src_headings),
        "target_headings": len(tgt_headings),
        "heading_ratio": round(heading_ratio, 3),
        "media_leaks": len(media_leaks),
        "shared_urls": len(shared_urls),
        "fingerprint_overlap": round(fingerprint_overlap, 4),
        "shared_numbers": shared_nums[:20],
        "shared_entities": shared_ents[:20],
        "issues": issues,
    }


# ---------------- Vector Backends (Layer B) ----------------

def l2_normalize(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [x / norm for x in vec]


def cosine_sim(v1: Sequence[float], v2: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(v1, v2))


def rank_values(values: Sequence[float]) -> List[float]:
    """Compute average ranks (1-based) with tie handling."""
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 4:
        return None
    rx = rank_values(xs)
    ry = rank_values(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def embed_with_ollama(texts: List[str], model: str = "bge-m3", base_url: str = "http://localhost:11434") -> List[List[float]]:
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [l2_normalize(v) for v in data["embeddings"]]


def embed_with_fastembed(texts: List[str], model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2") -> List[List[float]]:
    from fastembed import TextEmbedding  # type: ignore

    embedder = TextEmbedding(model_name=model)
    return [l2_normalize(list(v)) for v in embedder.embed(texts)]


def embed_with_sentence_transformers(texts: List[str], model: str = "BAAI/bge-m3") -> List[List[float]]:
    from sentence_transformers import SentenceTransformer  # type: ignore

    st = SentenceTransformer(model)
    vecs = st.encode(texts, normalize_embeddings=True)
    return [list(map(float, v)) for v in vecs]


def embed_with_gemini(texts: List[str], model: str = "gemini-embedding-001") -> List[List[float]]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents?key={api_key}"
    out: List[List[float]] = []
    # Batch in groups of 50
    for i in range(0, len(texts), 50):
        batch = texts[i : i + 50]
        body = {
            "requests": [
                {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": t[:6000]}]},
                    "taskType": "SEMANTIC_SIMILARITY",
                }
                for t in batch
            ]
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for emb in data["embeddings"]:
            out.append(l2_normalize(emb["values"]))
    return out


def detect_and_embed(
    texts: List[str], backend: str, model: Optional[str]
) -> Tuple[Optional[str], Optional[str], Optional[List[List[float]]], Optional[str]]:
    """Return (backend_used, model_used, vectors, skip_reason)."""
    if backend == "none":
        return None, None, None, "Layer B disabled via --backend none"

    candidates: List[Tuple[str, str]] = []
    if backend == "auto":
        # Prefer 100% free local backends only in auto mode (never spend API quota unprompted)
        candidates = [
            ("fastembed", model or "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"),
            ("sentence-transformers", model or "BAAI/bge-m3"),
            ("ollama", model or "bge-m3"),
        ]
    else:
        default_models = {
            "fastembed": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
            "sentence-transformers": "BAAI/bge-m3",
            "ollama": "bge-m3",
            "gemini": "gemini-embedding-001",
        }
        candidates = [(backend, model or default_models.get(backend, ""))]

    errors: List[str] = []
    for name, mdl in candidates:
        try:
            if name == "fastembed":
                vecs = embed_with_fastembed(texts, mdl)
                return name, mdl, vecs, None
            if name == "sentence-transformers":
                vecs = embed_with_sentence_transformers(texts, mdl)
                return name, mdl, vecs, None
            if name == "ollama":
                vecs = embed_with_ollama(texts, mdl)
                return name, mdl, vecs, None
            if name == "gemini":
                vecs = embed_with_gemini(texts, mdl)
                return name, mdl, vecs, None
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    return None, None, None, "No vector backend available (" + "; ".join(errors) + ")"


def mean_pool_normalized(vecs: List[List[float]]) -> List[float]:
    if not vecs:
        return []
    dim = len(vecs[0])
    acc = [0.0] * dim
    for v in vecs:
        for i, x in enumerate(v):
            acc[i] += x
    return l2_normalize([x / len(vecs) for x in acc])


def run_layer_b(
    source_chunks: List[Dict[str, Any]],
    target_chunks: List[Dict[str, Any]],
    backend: str,
    model: Optional[str],
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    if not source_chunks or not target_chunks:
        return {"status": "SKIPPED", "reason": "Insufficient chunks for semantic comparison"}

    all_texts = [c["clean"] for c in source_chunks] + [c["clean"] for c in target_chunks]
    used_backend, used_model, vecs, err = detect_and_embed(all_texts, backend, model)
    if vecs is None:
        return {"status": "SKIPPED", "reason": err}

    src_vecs = vecs[: len(source_chunks)]
    tgt_vecs = vecs[len(source_chunks) :]

    doc_src = mean_pool_normalized(src_vecs)
    doc_tgt = mean_pool_normalized(tgt_vecs)
    doc_cosine = cosine_sim(doc_src, doc_tgt)

    matches: List[Dict[str, Any]] = []
    for t_idx, tv in enumerate(tgt_vecs):
        best_s = 0
        best_sim = -1.0
        for s_idx, sv in enumerate(src_vecs):
            sim = cosine_sim(tv, sv)
            if sim > best_sim:
                best_sim = sim
                best_s = s_idx
        matches.append(
            {
                "target_idx": t_idx,
                "target_lines": f"L{target_chunks[t_idx]['start_line']}-L{target_chunks[t_idx]['end_line']}",
                "target_heading": target_chunks[t_idx]["heading"],
                "target_preview": target_chunks[t_idx]["preview"],
                "best_source_idx": best_s,
                "best_source_lines": f"L{source_chunks[best_s]['start_line']}-L{source_chunks[best_s]['end_line']}",
                "best_source_preview": source_chunks[best_s]["preview"],
                "max_sim": round(best_sim, 4),
            }
        )

    sims = [m["max_sim"] for m in matches]
    mean_max_sim = sum(sims) / len(sims)
    warn_th = thresholds["chunk_sim_warn"]
    high_th = thresholds["chunk_sim_high"]
    hot_matches = [m for m in matches if m["max_sim"] >= warn_th]
    severe_matches = [m for m in matches if m["max_sim"] >= high_th]
    high_match_ratio = len(hot_matches) / len(matches)
    severe_match_ratio = len(severe_matches) / len(matches)

    # Max consecutive hot chunks
    max_consec = 0
    cur_consec = 0
    for m in matches:
        if m["max_sim"] >= warn_th:
            cur_consec += 1
            max_consec = max(max_consec, cur_consec)
        else:
            cur_consec = 0

    # Spearman rho across chunks (both all chunks and meaningfully matched chunks >= 0.60)
    rho_all = spearman_rho([m["target_idx"] for m in matches], [m["best_source_idx"] for m in matches])
    matched_for_order = [m for m in matches if m["max_sim"] >= max(0.55, warn_th - 0.15)]
    rho_matched = spearman_rho(
        [m["target_idx"] for m in matched_for_order],
        [m["best_source_idx"] for m in matched_for_order],
    )

    issues: List[Dict[str, Any]] = []
    if high_match_ratio > thresholds["max_high_match_ratio"]:
        issues.append(
            {
                "severity": "FAIL",
                "code": "HIGH_CHUNK_SIMILARITY_RATIO",
                "message": (
                    f"{len(hot_matches)}/{len(matches)} 段（{high_match_ratio:.1%}）与原文段落语义高度重合"
                    f"（≥ {warn_th:.2f}），超过安全上限 {thresholds['max_high_match_ratio']:.0%}。"
                ),
            }
        )
    if max_consec > thresholds["max_consecutive_hot"]:
        issues.append(
            {
                "severity": "FAIL",
                "code": "CONSECUTIVE_MIRROR_BLOCK",
                "message": f"出现连续 {max_consec} 段高匹配热区（上限 {int(thresholds['max_consecutive_hot'])} 段），存在整块翻译或拼盘搬运风险。",
            }
        )
    if rho_matched is not None and rho_matched > thresholds["max_spearman_rho"] and high_match_ratio >= 0.25:
        issues.append(
            {
                "severity": "FAIL",
                "code": "MONOTONIC_ORDER_MIRROR",
                "message": (
                    f"段落顺序与原文呈单调对齐（Spearman ρ = {rho_matched:.3f} > {thresholds['max_spearman_rho']:.2f}），"
                    "说明大纲骨架仍在顺着原文顺序展开，建议彻底打散重组。"
                ),
            }
        )
    elif rho_matched is not None and rho_matched > thresholds["max_spearman_rho"]:
        issues.append(
            {
                "severity": "WARN",
                "code": "ORDER_TENDENCY_WARN",
                "message": f"部分匹配段落顺序与原文接近（Spearman ρ = {rho_matched:.3f}），建议进一步打散叙事顺序。",
            }
        )
    if doc_cosine >= thresholds["doc_sim_warn"]:
        issues.append(
            {
                "severity": "WARN",
                "code": "HIGH_DOC_COSINE",
                "message": f"全文跨语种语义余弦相似度较高（{doc_cosine:.4f} ≥ {thresholds['doc_sim_warn']:.2f}），请确保独立观点与增量充足。",
            }
        )

    top_hot = sorted(matches, key=lambda x: x["max_sim"], reverse=True)[:8]

    return {
        "status": "OK",
        "backend": used_backend,
        "model": used_model,
        "source_chunks": len(source_chunks),
        "target_chunks": len(target_chunks),
        "doc_cosine": round(doc_cosine, 4),
        "mean_max_sim": round(mean_max_sim, 4),
        "high_match_count": len(hot_matches),
        "high_match_ratio": round(high_match_ratio, 4),
        "severe_match_count": len(severe_matches),
        "severe_match_ratio": round(severe_match_ratio, 4),
        "max_consecutive_hot": max_consec,
        "spearman_rho_all": round(rho_all, 4) if rho_all is not None else None,
        "spearman_rho_matched": round(rho_matched, 4) if rho_matched is not None else None,
        "top_hot_chunks": top_hot,
        "all_matches": matches,
        "issues": issues,
    }


def evaluate_verdict(layer_a: Dict[str, Any], layer_b: Dict[str, Any]) -> str:
    all_issues = list(layer_a.get("issues", [])) + list(layer_b.get("issues", []))
    if any(i["severity"] == "FAIL" for i in all_issues):
        return "NEEDS_RESTRUCTURE"
    if any(i["severity"] == "WARN" for i in all_issues):
        return "PASS_WITH_WARNINGS"
    return "PASS"


def render_markdown_report(
    source_path: str,
    target_path: str,
    verdict: str,
    layer_a: Dict[str, Any],
    layer_b: Dict[str, Any],
    thresholds: Dict[str, float],
) -> str:
    lines: List[str] = [
        "# 跨语种防搬运预检报告 (`repost_audit`)",
        "",
        f"- **对比源文件**：`{source_path}`",
        f"- **待检成品**：`{target_path}`",
        f"- **综合结论**：**`{verdict}`**",
        "",
        "---",
        "",
        "## 1. 核心指标总览",
        "",
        "| 维度 | 指标 | 实测值 | 安全参考线 |",
        "| :--- | :--- | :---: | :---: |",
        f"| Layer A 静态规则 | 源平台媒体外链残留 (`twimg`) | {layer_a['media_leaks']} 处 | 0 处 |",
        f"| Layer A 静态规则 | 章节标题数量（原 vs 新） | {layer_a['source_headings']} vs {layer_a['target_headings']} | 结构明显重组 |",
        f"| Layer A 静态规则 | 数字/专有实体指纹重合率 | {layer_a['fingerprint_overlap']:.1%} | < {thresholds['max_entity_overlap']:.0%} |",
    ]
    if layer_b.get("status") == "OK":
        rho_val = layer_b["spearman_rho_matched"]
        rho_str = f"{rho_val:.3f}" if rho_val is not None else "N/A"
        lines.extend(
            [
                f"| Layer B 跨语种向量 | 向量后端 / 模型 | `{layer_b['backend']}` / `{layer_b['model']}` | — |",
                f"| Layer B 跨语种向量 | 全文余弦相似度 (`doc_cosine`) | **{layer_b['doc_cosine']:.4f}** | < {thresholds['doc_sim_warn']:.2f} |",
                f"| Layer B 跨语种向量 | 段落平均最高相似度 (`mean_max_sim`) | **{layer_b['mean_max_sim']:.4f}** | 越低越独立 |",
                f"| Layer B 跨语种向量 | 高匹配段占比 (≥ {thresholds['chunk_sim_warn']:.2f}) | **{layer_b['high_match_count']}/{layer_b['target_chunks']} ({layer_b['high_match_ratio']:.1%})** | ≤ {thresholds['max_high_match_ratio']:.0%} |",
                f"| Layer B 跨语种向量 | 强镜像段占比 (≥ {thresholds['chunk_sim_high']:.2f}) | **{layer_b['severe_match_count']}/{layer_b['target_chunks']} ({layer_b['severe_match_ratio']:.1%})** | 尽量为 0% |",
                f"| Layer B 跨语种向量 | 最长连续高匹配段数 | **{layer_b['max_consecutive_hot']} 段** | ≤ {int(thresholds['max_consecutive_hot'])} 段 |",
                f"| Layer B 跨语种向量 | 结构顺序单调性 (`Spearman ρ`) | **{rho_str}** | ≤ {thresholds['max_spearman_rho']:.2f} |",
            ]
        )
    else:
        lines.append(f"| Layer B 跨语种向量 | 状态 | SKIPPED（{layer_b.get('reason', '')}） | 建议启用本地 `fastembed` 或 `ollama bge-m3` |")

    all_issues = list(layer_a.get("issues", [])) + list(layer_b.get("issues", []))
    lines.extend(["", "## 2. 风险项与修改建议", ""])
    if not all_issues:
        lines.append("未检测到高危搬运或同源镜像信号。")
    else:
        for idx, issue in enumerate(all_issues, start=1):
            lines.append(f"{idx}. **[{issue['severity']}] `{issue['code']}`**：{issue['message']}")

    if layer_b.get("status") == "OK":
        lines.extend(
            [
                "",
                "## 3. 语义相似度最高的段落定位（Top 8）",
                "",
                "| 成品段落 | 最高余弦分 | 对应原文段 | 成品片段预览 | 原文命中片段预览 |",
                "| :--- | :---: | :--- | :--- | :--- |",
            ]
        )
        for m in layer_b["top_hot_chunks"]:
            t_prev = m["target_preview"].replace("|", "\\|")
            s_prev = m["best_source_preview"].replace("|", "\\|")
            flag = " 🔴" if m["max_sim"] >= thresholds["chunk_sim_high"] else (" 🟡" if m["max_sim"] >= thresholds["chunk_sim_warn"] else "")
            lines.append(
                f"| #{m['target_idx']+1} ({m['target_lines']}) | **{m['max_sim']:.4f}**{flag} | #{m['best_source_idx']+1} ({m['best_source_lines']}) | {t_prev} | {s_prev} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-language anti-repost & originality auditor.")
    parser.add_argument("--source", required=True, help="Path to source article (e.g., original English .md)")
    parser.add_argument("--target", required=True, help="Path to target/rewritten article (e.g., Chinese .md)")
    parser.add_argument(
        "--backend",
        choices=["auto", "fastembed", "ollama", "sentence-transformers", "gemini", "none"],
        default="auto",
        help="Vector embedding backend for Layer B (default: auto local-only)",
    )
    parser.add_argument("--model", default=None, help="Override embedding model name")
    parser.add_argument("--chunk-warn", type=float, default=DEFAULT_THRESHOLDS["chunk_sim_warn"], help="Chunk cosine warning threshold")
    parser.add_argument("--chunk-high", type=float, default=DEFAULT_THRESHOLDS["chunk_sim_high"], help="Chunk cosine severe threshold")
    parser.add_argument("--report", default=None, help="Optional path to write Markdown audit report")
    parser.add_argument("--json", action="store_true", help="Print JSON output to stdout")
    args = parser.parse_args()

    source_text = Path(args.source).read_text(encoding="utf-8")
    target_text = Path(args.target).read_text(encoding="utf-8")

    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds["chunk_sim_warn"] = args.chunk_warn
    thresholds["chunk_sim_high"] = args.chunk_high

    layer_a = run_layer_a(source_text, target_text, thresholds)
    source_chunks = split_chunks(source_text)
    target_chunks = split_chunks(target_text)
    layer_b = run_layer_b(source_chunks, target_chunks, args.backend, args.model, thresholds)
    verdict = evaluate_verdict(layer_a, layer_b)

    report_md = render_markdown_report(args.source, args.target, verdict, layer_a, layer_b, thresholds)
    if args.report:
        Path(args.report).write_text(report_md, encoding="utf-8")

    if args.json:
        compact_b = {k: v for k, v in layer_b.items() if k != "all_matches"}
        print(json.dumps({"verdict": verdict, "layer_a": layer_a, "layer_b": compact_b}, ensure_ascii=False, indent=2))
    else:
        print(report_md)

    return 0 if verdict in ("PASS", "PASS_WITH_WARNINGS") else 2


if __name__ == "__main__":
    sys.exit(main())
