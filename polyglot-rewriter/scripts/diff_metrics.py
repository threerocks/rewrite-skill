#!/usr/bin/env python3
"""
Lightweight, zero-dependency rewrite & anti-plagiarism diff metrics checker.
Supports Chinese, Japanese, English, and mixed Markdown texts.

Usage:
    python3 diff_metrics.py --orig original.md --new rewritten.md [--intensity L2] [--json]
"""

import argparse
import difflib
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple


THRESHOLDS = {
    "L1": {"max_4gram": 0.45, "max_span": 20},
    "L2": {"max_4gram": 0.15, "max_span": 10},
    "L3": {"max_4gram": 0.08, "max_span": 7},
}

# Match CJK characters individually, or Latin/numeric words as single tokens.
TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*"
)

SENTENCE_SPLIT_RE = re.compile(r"[。！？!?;\n]+|(?<!\d)\.(?!\d)\s+")


def strip_markdown_noise(text: str) -> str:
    """Remove fenced code blocks, inline code, URLs, and Markdown formatting tokens."""
    # Remove fenced code blocks (anchors that should not be rewritten)
    text = re.sub(r"```[\s\S]*?```", " ", text)
    # Remove inline code
    text = re.sub(r"`[^`]+`", " ", text)
    # Replace markdown links [label](url) with label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove raw URLs
    text = re.sub(r"https?://\S+", " ", text)
    # Remove markdown heading / list / blockquote markers
    text = re.sub(r"(?m)^\s{0,3}(?:#{1,6}|[-*+>]|\d+\.)\s+", "", text)
    # Remove emphasis markers
    text = re.sub(r"[*_~]+", "", text)
    return text


def tokenize(text: str) -> List[str]:
    cleaned = strip_markdown_noise(text)
    return [tok.lower() for tok in TOKEN_RE.findall(cleaned)]


def make_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def ngram_overlap_rate(orig_tokens: List[str], new_tokens: List[str], n: int) -> float:
    """Fraction of n-grams in the rewritten text that also appear in the original."""
    new_ngrams = make_ngrams(new_tokens, n)
    if not new_ngrams:
        return 0.0
    orig_set = set(make_ngrams(orig_tokens, n))
    hits = sum(1 for ng in new_ngrams if ng in orig_set)
    return hits / len(new_ngrams)


def jaccard_similarity(orig_tokens: List[str], new_tokens: List[str]) -> float:
    s1, s2 = set(orig_tokens), set(new_tokens)
    if not s1 and not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def join_tokens_readable(tokens: List[str]) -> str:
    """Reconstruct a readable snippet from mixed CJK/Latin tokens."""
    out: List[str] = []
    for tok in tokens:
        if not out:
            out.append(tok)
            continue
        prev = out[-1]
        is_latin_prev = bool(re.match(r"^[A-Za-z0-9]", prev))
        is_latin_curr = bool(re.match(r"^[A-Za-z0-9]", tok))
        if is_latin_prev and is_latin_curr:
            out.append(" " + tok)
        elif is_latin_prev != is_latin_curr:
            out.append(" " + tok)
        else:
            out.append(tok)
    return "".join(out)


def find_longest_common_spans(
    orig_tokens: List[str], new_tokens: List[str], min_len: int = 5, top_k: int = 5
) -> List[Dict[str, object]]:
    """Find top-k longest non-overlapping contiguous matching token spans in new_tokens."""
    if not orig_tokens or not new_tokens:
        return []

    # Build index of orig token positions for fast matching
    positions: Dict[str, List[int]] = {}
    for idx, tok in enumerate(orig_tokens):
        positions.setdefault(tok, []).append(idx)

    spans: List[Tuple[int, int, int]] = []  # (length, new_start, new_end)
    n_new = len(new_tokens)
    n_orig = len(orig_tokens)
    i = 0
    while i < n_new:
        tok = new_tokens[i]
        best_len = 0
        if tok in positions:
            for orig_idx in positions[tok]:
                # Skip if this match is strictly inside a longer match starting earlier
                if i > 0 and orig_idx > 0 and new_tokens[i - 1] == orig_tokens[orig_idx - 1]:
                    continue
                k = 0
                while (
                    i + k < n_new
                    and orig_idx + k < n_orig
                    and new_tokens[i + k] == orig_tokens[orig_idx + k]
                ):
                    k += 1
                if k > best_len:
                    best_len = k
        if best_len >= min_len:
            spans.append((best_len, i, i + best_len))
            i += best_len
        else:
            i += 1

    spans.sort(key=lambda x: x[0], reverse=True)
    results = []
    seen_snippets = set()
    for length, start, end in spans:
        snippet = join_tokens_readable(new_tokens[start:end])
        if snippet in seen_snippets:
            continue
        seen_snippets.add(snippet)
        results.append({"length_units": length, "snippet": snippet})
        if len(results) >= top_k:
            break
    return results


def sentence_length_stats(text: str) -> Tuple[float, float]:
    """Return (average sentence length, sentence length std dev / burstiness)."""
    cleaned = strip_markdown_noise(text)
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    if not sentences:
        return 0.0, 0.0
    lengths = [len(TOKEN_RE.findall(s)) for s in sentences]
    lengths = [l for l in lengths if l > 0]
    if not lengths:
        return 0.0, 0.0
    avg = sum(lengths) / len(lengths)
    variance = sum((l - avg) ** 2 for l in lengths) / len(lengths)
    return avg, math.sqrt(variance)


def split_paragraphs(text: str) -> List[str]:
    """Split text into logical non-empty paragraphs for readable diff alignment."""
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []
    blocks = [b.strip() for b in re.split(r"\n{2,}", normalized) if b.strip()]
    # If text uses single newlines per paragraph (e.g. fiction/short dialogue), split by line
    if len(blocks) == 1 and "\n" in blocks[0]:
        return [ln.strip() for ln in blocks[0].splitlines() if ln.strip()]
    return blocks


def render_inline_diff(old_para: str, new_para: str) -> str:
    """Render fine-grained inline Markdown diff (~~deleted~~ / **inserted**)."""
    sm = difflib.SequenceMatcher(None, old_para, new_para, autojunk=False)
    parts: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        old_seg = old_para[i1:i2]
        new_seg = new_para[j1:j2]
        if tag == "equal":
            parts.append(old_seg)
        elif tag == "delete":
            parts.append(f"~~{old_seg}~~")
        elif tag == "insert":
            parts.append(f"**{new_seg}**")
        elif tag == "replace":
            parts.append(f"~~{old_seg}~~→**{new_seg}**")
    return "".join(parts)


def build_visual_diff_markdown(
    orig_text: str, new_text: str, res: Dict[str, object], style: str = "auto"
) -> str:
    """Build a human-readable Markdown comparison report for any Polyglot Rewriter task."""
    m = res["metrics"]
    orig_paras = split_paragraphs(orig_text)
    new_paras = split_paragraphs(new_text)

    lines = [
        "# Polyglot Rewriter 改动对比报告",
        "",
        "## 1. 量化指标总览",
        "",
        "| 指标 | 原文 | 改写后 | 说明 |",
        "| :--- | :---: | :---: | :--- |",
        f"| 字/词规模 | {m['orig_units']} | {m['new_units']} | 变化 `{m['length_change_pct']:+.1f}%` |",
        f"| 4-gram 重合率 | — | **{m['ngram_4_overlap_pct']:.1f}%** | 强度 `{res['intensity']}` 上限 ≤ {res['thresholds']['max_4gram_pct']:.0f}% |",
        f"| 最长连续重合 | — | **{m['max_common_span_units']} units** | 上限 ≤ {res['thresholds']['max_span_units']} units |",
        f"| 平均句长 | {m['orig_avg_sentence_units']} | {m['new_avg_sentence_units']} | 单位：字/词 |",
        f"| 句长波动 (Burstiness σ) | {m['orig_sent_std']} | {m['new_sent_std']} | 波动越大越接近自然人类节奏 |",
        "",
        "## 2. 逐段改动明细",
        "",
    ]

    sm = difflib.SequenceMatcher(None, orig_paras, new_paras, autojunk=False)
    changed_blocks = 0
    unchanged_count = 0

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            unchanged_count += (i2 - i1)
            continue

        if tag == "replace":
            old_slice = orig_paras[i1:i2]
            new_slice = new_paras[j1:j2]
            pair_count = min(len(old_slice), len(new_slice))

            for k in range(pair_count):
                changed_blocks += 1
                op, np_ = old_slice[k], new_slice[k]
                ratio = difflib.SequenceMatcher(None, op, np_, autojunk=False).ratio()
                use_inline = (style == "inline") or (style == "auto" and ratio >= 0.60)
                lines.append(f"### 改动 #{changed_blocks}（第 {i1 + k + 1} 段，相似度 {ratio:.0%}）")
                if use_inline:
                    lines.append("")
                    lines.append(render_inline_diff(op, np_))
                else:
                    lines.append("")
                    lines.append(f"- **原文**：{op}")
                    lines.append(f"- **改写**：{np_}")
                lines.append("")

            # Handle leftover unmatched paragraphs in replace block
            for extra_o in old_slice[pair_count:]:
                changed_blocks += 1
                lines.append(f"### 改动 #{changed_blocks}（删除段落）")
                lines.append("")
                lines.append(f"- ~~{extra_o}~~")
                lines.append("")
            for extra_n in new_slice[pair_count:]:
                changed_blocks += 1
                lines.append(f"### 改动 #{changed_blocks}（新增段落）")
                lines.append("")
                lines.append(f"- **{extra_n}**")
                lines.append("")

        elif tag == "delete":
            for idx in range(i1, i2):
                changed_blocks += 1
                lines.append(f"### 改动 #{changed_blocks}（删除第 {idx + 1} 段）")
                lines.append("")
                lines.append(f"- ~~{orig_paras[idx]}~~")
                lines.append("")

        elif tag == "insert":
            for idx in range(j1, j2):
                changed_blocks += 1
                lines.append(f"### 改动 #{changed_blocks}（新增段落）")
                lines.append("")
                lines.append(f"- **{new_paras[idx]}**")
                lines.append("")

    if changed_blocks == 0:
        lines.append("原文与改写稿完全一致，无差异。")
    elif unchanged_count > 0:
        lines.append(f"> 注：另有 **{unchanged_count}** 个未发生变动的段落已折叠省略。")

    return "\n".join(lines)


def evaluate(orig_text: str, new_text: str, intensity: str) -> Dict[str, object]:
    orig_tokens = tokenize(orig_text)
    new_tokens = tokenize(new_text)

    ngram_4 = ngram_overlap_rate(orig_tokens, new_tokens, 4)
    ngram_5 = ngram_overlap_rate(orig_tokens, new_tokens, 5)
    jaccard = jaccard_similarity(orig_tokens, new_tokens)
    top_spans = find_longest_common_spans(orig_tokens, new_tokens, min_len=5, top_k=5)
    max_span_len = top_spans[0]["length_units"] if top_spans else 0

    orig_units = len(orig_tokens)
    new_units = len(new_tokens)
    length_change_pct = ((new_units - orig_units) / orig_units * 100.0) if orig_units else 0.0

    orig_avg_sent, orig_sent_std = sentence_length_stats(orig_text)
    new_avg_sent, new_sent_std = sentence_length_stats(new_text)

    rule = THRESHOLDS[intensity]
    passed = (ngram_4 <= rule["max_4gram"]) and (max_span_len <= rule["max_span"])

    reasons = []
    if ngram_4 > rule["max_4gram"]:
        reasons.append(
            f"4-gram overlap {ngram_4:.1%} exceeds {intensity} limit ({rule['max_4gram']:.0%})"
        )
    if max_span_len > rule["max_span"]:
        reasons.append(
            f"Longest contiguous match ({max_span_len} units) exceeds {intensity} limit ({rule['max_span']} units)"
        )

    return {
        "intensity": intensity,
        "status": "PASS" if passed else "NEEDS_REWRITE",
        "reasons": reasons,
        "metrics": {
            "orig_units": orig_units,
            "new_units": new_units,
            "length_change_pct": round(length_change_pct, 1),
            "ngram_4_overlap_pct": round(ngram_4 * 100, 1),
            "ngram_5_overlap_pct": round(ngram_5 * 100, 1),
            "jaccard_lexical_pct": round(jaccard * 100, 1),
            "max_common_span_units": max_span_len,
            "orig_avg_sentence_units": round(orig_avg_sent, 1),
            "new_avg_sentence_units": round(new_avg_sent, 1),
            "orig_sent_std": round(orig_sent_std, 1),
            "new_sent_std": round(new_sent_std, 1),
        },
        "thresholds": {
            "max_4gram_pct": round(rule["max_4gram"] * 100, 1),
            "max_span_units": rule["max_span"],
        },
        "top_common_spans": top_spans,
    }


def format_report(res: Dict[str, object]) -> str:
    m = res["metrics"]
    t = res["thresholds"]
    lines = [
        f"=== Polyglot Rewriter Diff Metrics ({res['intensity']}) ===",
        f"Status             : {res['status']}",
        f"Token Units        : {m['orig_units']} -> {m['new_units']} ({m['length_change_pct']:+.1f}%)",
        f"4-gram Overlap     : {m['ngram_4_overlap_pct']:.1f}% (limit <= {t['max_4gram_pct']:.0f}%)",
        f"5-gram Overlap     : {m['ngram_5_overlap_pct']:.1f}%",
        f"Lexical Jaccard    : {m['jaccard_lexical_pct']:.1f}%",
        f"Max Contiguous Span: {m['max_common_span_units']} units (limit <= {t['max_span_units']})",
        f"Avg Sentence Length: {m['orig_avg_sentence_units']} -> {m['new_avg_sentence_units']} units",
        f"Sentence Burstiness: {m['orig_sent_std']} -> {m['new_sent_std']} (std dev)",
    ]
    if res["reasons"]:
        lines.append("Warnings:")
        for r in res["reasons"]:
            lines.append(f"  - {r}")
    if res["top_common_spans"]:
        lines.append("Top Contiguous Overlaps (rewrite targets if not anchored terms):")
        for idx, sp in enumerate(res["top_common_spans"], 1):
            lines.append(f"  {idx}. [{sp['length_units']} units] {sp['snippet']}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate rewrite uniqueness, burstiness, and render explicit diff comparisons."
    )
    parser.add_argument("--orig", required=True, help="Path to original text file")
    parser.add_argument("--new", required=True, help="Path to rewritten text file")
    parser.add_argument(
        "--intensity",
        choices=["L1", "L2", "L3"],
        default="L2",
        help="Rewrite intensity threshold (default: L2)",
    )
    parser.add_argument("--show-diff", action="store_true", help="Print Markdown visual diff comparison to stdout")
    parser.add_argument("--diff-report", help="Write full Markdown visual diff report to file")
    parser.add_argument(
        "--diff-style",
        choices=["auto", "inline", "side"],
        default="auto",
        help="Visual diff style: auto (inline for light edits, stacked for deep rewrites), inline, or side",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON instead of text report")
    args = parser.parse_args()

    orig_path = Path(args.orig)
    new_path = Path(args.new)
    if not orig_path.is_file():
        print(f"Error: original file not found: {orig_path}", file=sys.stderr)
        return 2
    if not new_path.is_file():
        print(f"Error: rewritten file not found: {new_path}", file=sys.stderr)
        return 2

    orig_text = orig_path.read_text(encoding="utf-8")
    new_text = new_path.read_text(encoding="utf-8")
    result = evaluate(orig_text, new_text, args.intensity)

    visual_md = None
    if args.show_diff or args.diff_report:
        visual_md = build_visual_diff_markdown(orig_text, new_text, result, style=args.diff_style)
        if args.diff_report:
            Path(args.diff_report).write_text(visual_md + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_report(result))
        if args.show_diff and visual_md:
            print("\n" + visual_md)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
