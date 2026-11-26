#!/usr/bin/env python3
"""
Controllable, protection-aware surface humanization & anti-AI-detection noise engine.
Designed for Polyglot Rewriter's `anti_detect` modes (stealth / strong / patch).

Zero external dependencies (Python 3 standard library only).

Usage:
    python3 humanize_noise.py --input draft.md --output draft.bypass.md --level stealth --genre article
    python3 humanize_noise.py --input draft.md --output draft.bypass.md --level strong --genre book --seed 42 --report changes.md
"""

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Curated Randomization Pools (Tier 1: stealth, Tier 2: strong)
# ---------------------------------------------------------------------------

# Context-safe small quantifier number style variations (non-anchor contexts)
NUM_STYLE_PAIRS: List[Tuple[str, str]] = [
    ("1个", "一个"), ("一个", "1个"),
    ("2个", "两个"), ("两个", "2个"),
    ("3个", "三个"), ("三个", "3个"),
    ("1次", "一次"), ("一次", "1次"),
    ("2次", "两次"), ("两次", "2次"),
    ("3次", "三次"), ("三次", "3次"),
    ("2天", "两天"), ("两天", "2天"),
    ("3天", "三天"), ("三天", "3天"),
    ("5天", "五天"), ("五天", "5天"),
    ("2年", "两年"), ("两年", "2年"),
    ("3年", "三年"), ("三年", "3年"),
    ("5年", "五年"), ("五年", "5年"),
    ("10年", "十年"), ("十年", "10年"),
    ("2种", "两种"), ("两种", "2种"),
    ("3种", "三种"), ("三种", "3种"),
    ("2步", "两步"), ("两步", "2步"),
    ("3步", "三步"), ("三步", "3步"),
    ("2句", "两句"), ("两句", "2句"),
    ("3句", "三句"), ("三句", "3句"),
]

# Verified adverbial "地" -> "的" phrases (100% safe, zero false positives like 土地/地方)
DE_DI_PHRASES: List[str] = [
    "慢慢地", "悄悄地", "静静地", "缓缓地", "轻轻地", "深深地", "紧紧地",
    "狠狠地", "默默地", "迅速地", "明显地", "彻底地", "不断地", "逐渐地",
    "渐渐地", "突然地", "意外地", "自然地", "清晰地", "冷静地", "平静地",
    "飞快地", "拼命地", "仔细地", "认真地", "轻松地", "简单地", "直接地",
    "暗暗地", "隐隐地", "微微地", "淡淡地", "冷冷地", "死死地", "牢牢地",
    "稳稳地", "远远地", "早早地", "匆匆地", "急急地", "偷偷地", "呆呆地",
    "傻傻地", "直直地", "硬生生地", "不由自主地", "毫不犹豫地", "下意识地",
    "莫名其妙地", "小心翼翼地", "若无其事地", "理所当然地", "顺理成章地",
    "轻而易举地", "毫无疑问地", "不可避免地", "不知不觉地", "情不自禁地",
    "目不转睛地", "面无表情地", "漫不经心地", "意味深长地", "不动声色地",
    "干脆利落地", "原原本本地", "一五一十地", "毫不客气地", "耐心地",
    "熟练地", "顺利地", "疯狂地", "剧烈地", "猛烈地", "艰难地", "准确地",
]

# High-plausibility phrase-level Chinese IME slip pairs (natural human habits, never gibberish)
IME_SLIP_PAIRS: List[Tuple[str, str]] = [
    ("作为", "做为"), ("做法", "作法"), ("当作", "当做"), ("看作", "看做"),
    ("称作", "称做"), ("化作", "化做"), ("装作", "装做"), ("好像", "好象"),
    ("就像", "就象"), ("想象", "想像"), ("印象", "印像"), ("形象", "形像"),
    ("时候", "时侯"), ("等候", "等侯"), ("觉得", "觉的"), ("记得", "记的"),
    ("变得", "变的"), ("显得", "显的"), ("懂得", "懂的"), ("值得", "值的"),
    ("舍得", "舍的"), ("部分", "部份"), ("成分", "成份"), ("身份", "身分"),
    ("账号", "帐号"), ("账户", "帐户"), ("记账", "记帐"), ("结账", "结帐"),
    ("算账", "算帐"), ("交代", "交待"), ("度过", "渡过"), ("登录", "登陆"),
    ("按捺", "按耐"), ("迫不及待", "迫不急待"), ("一如既往", "一如继往"),
    ("莫名其妙", "莫明其妙"), ("按部就班", "按步就班"), ("竟然", "尽然"),
    ("制定", "制订"), ("融化", "溶化"), ("功夫", "工夫"), ("以致", "以至"),
    ("截止", "截至"), ("震动", "振动"), ("爆发", "暴发"), ("蔓延", "漫延"),
    ("部署", "布署"), ("发泄", "发泻"), ("寒暄", "寒喧"), ("松弛", "松驰"),
    ("抱怨", "报怨"), ("偶尔", "偶而"), ("纯粹", "纯碎"), ("毕竟", "毕竞"),
    ("已经", "己经"), ("必须", "必需"), ("联结", "连接"), ("原型", "原形"),
    ("启事", "启示"), ("连绵", "联绵"),
]

# Patterns that must NEVER be touched inside a line
PROTECTED_INLINE_PATTERNS = [
    re.compile(r"`[^`]+`"),                                         # inline code
    re.compile(r"!?\[[^\]]*\]\([^)]+\)"),                           # markdown links & images
    re.compile(r"https?://\S+"),                                    # raw URLs
    re.compile(r"<[^>]+>"),                                         # HTML tags
    re.compile(r"\[\d+(?:\s*[-,–]\s*\d+)*\]"),                      # numeric citations [1], [1-3]
    re.compile(r"\([A-Z][A-Za-z\s.&]+,\s*\d{4}[a-z]?\)"),           # author-year citations
    re.compile(r"(?<![A-Za-z])\d+(?:[.,:/-]\d+)+%?"),               # decimals, dates, ratios, thousands
    re.compile(r"\d+%"),                                            # percentages
    re.compile(r"\bv\d+(?:\.\d+)+\b"),                              # software versions
]

CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
UNIT_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")


@dataclass
class Candidate:
    line_idx: int
    start: int
    end: int
    before: str
    after: str
    rule: str
    tier: int  # 1 = stealth, 2 = strong
    weight: float


@dataclass
class AppliedEdit:
    line_no: int
    rule: str
    tier: int
    before: str
    after: str
    context_before: str
    context_after: str


def is_protected_line(line: str) -> bool:
    """Return True if the entire line should be skipped (headings, tables, HRs, blank)."""
    stripped = line.strip()
    if not stripped:
        return True
    if re.match(r"^#{1,6}\s+", stripped):
        return True
    if re.match(r"^\|.*\|$", stripped):
        return True
    if re.match(r"^[-*_]{3,}$", stripped):
        return True
    if stripped.startswith("<!--") and stripped.endswith("-->"):
        return True
    return False


def get_line_prefix_len(line: str) -> int:
    """Protect leading Markdown blockquote/list markers."""
    m = re.match(r"^(\s*(?:>\s*|[-*+]\s+|\d+\.\s+)+)", line)
    return m.end() if m else 0


def find_protected_ranges(line: str) -> List[Tuple[int, int]]:
    ranges: List[Tuple[int, int]] = []
    prefix_len = get_line_prefix_len(line)
    if prefix_len > 0:
        ranges.append((0, prefix_len))
    for pat in PROTECTED_INLINE_PATTERNS:
        for m in pat.finditer(line):
            ranges.append((m.start(), m.end()))
    return ranges


def overlaps_protected(start: int, end: int, protected: List[Tuple[int, int]]) -> bool:
    for p_start, p_end in protected:
        if start < p_end and end > p_start:
            return True
    return False


def collect_candidates(
    lines: List[str], level: str, genre: str
) -> List[Candidate]:
    """Scan non-protected lines and collect all safe candidate perturbations."""
    candidates: List[Candidate] = []
    in_code_fence = False
    in_frontmatter = False

    for idx, line in enumerate(lines):
        stripped = line.strip()

        # YAML frontmatter at top of file
        if idx == 0 and stripped == "---":
            in_frontmatter = True
            continue
        if in_frontmatter:
            if stripped == "---":
                in_frontmatter = False
            continue

        # Fenced code blocks
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence or is_protected_line(line):
            continue

        protected = find_protected_ranges(line)
        line_len = len(line)

        # ---- Tier 1 (stealth) rules ----

        # 1. Chinese comma -> half-width comma (between normal chars)
        for m in re.finditer(r"(?<=[\u4e00-\u9fff0-9A-Za-z])，(?=[\u4e00-\u9fff0-9A-Za-z“（])", line):
            if not overlaps_protected(m.start(), m.end(), protected):
                candidates.append(Candidate(idx, m.start(), m.end(), "，", ",", "punct_comma_half", 1, 2.2))

        # 2. Chinese period -> half-width period (after CJK, not adjacent to Latin)
        for m in re.finditer(r"(?<=[\u4e00-\u9fff])。(?=$|[\u4e00-\u9fff”’）\s])", line):
            if not overlaps_protected(m.start(), m.end(), protected):
                candidates.append(Candidate(idx, m.start(), m.end(), "。", ".", "punct_period_half", 1, 1.8))

        # 3. Drop paragraph-end period on short/medium prose lines
        cjk_count = len(CJK_CHAR_RE.findall(line))
        if 10 <= cjk_count <= 130 and stripped.endswith("。") and not stripped.endswith("。”"):
            pos = line.rfind("。")
            if pos >= 0 and not overlaps_protected(pos, pos + 1, protected):
                candidates.append(Candidate(idx, pos, pos + 1, "。", "", "para_end_drop_period", 1, 2.5))

        # 4. Comma -> single space (only CJK on both sides; skip academic)
        if genre != "academic":
            for m in re.finditer(r"(?<=[\u4e00-\u9fff])，(?=[\u4e00-\u9fff])", line):
                if not overlaps_protected(m.start(), m.end(), protected):
                    candidates.append(Candidate(idx, m.start(), m.end(), "，", " ", "comma_to_space", 1, 1.3))

        # 5. Ellipsis / em-dash formatting variation
        for m in re.finditer(r"……", line):
            if not overlaps_protected(m.start(), m.end(), protected):
                candidates.append(Candidate(idx, m.start(), m.end(), "……", "......", "ellipsis_dash_var", 1, 1.2))
        for m in re.finditer(r"——", line):
            if not overlaps_protected(m.start(), m.end(), protected):
                candidates.append(Candidate(idx, m.start(), m.end(), "——", "--", "ellipsis_dash_var", 1, 1.0))

        # 6. CJK-Latin spacing micro-variation (remove one space between CJK and Latin/digit)
        for m in re.finditer(r"(?<=[\u4e00-\u9fff]) (?=[A-Za-z0-9])|(?<=[A-Za-z0-9]) (?=[\u4e00-\u9fff])", line):
            if not overlaps_protected(m.start(), m.end(), protected):
                candidates.append(Candidate(idx, m.start(), m.end(), " ", "", "cjk_latin_space", 1, 1.1))

        # 7. Safe small quantifier number style variation
        if genre != "academic":
            for old, new in NUM_STYLE_PAIRS:
                for m in re.finditer(re.escape(old), line):
                    # Ensure not part of a larger number
                    if m.start() > 0 and line[m.start() - 1].isdigit():
                        continue
                    if m.end() < line_len and line[m.end()].isdigit():
                        continue
                    if not overlaps_protected(m.start(), m.end(), protected):
                        candidates.append(Candidate(idx, m.start(), m.end(), old, new, "num_style_var", 1, 0.9))

        # ---- Tier 2 (strong) rules ----
        if level == "strong":
            # 8. Half-width exclamation / question mark
            for m in re.finditer(r"(?<=[\u4e00-\u9fff！])！", line):
                if not overlaps_protected(m.start(), m.end(), protected):
                    candidates.append(Candidate(idx, m.start(), m.end(), "！", "!", "punct_exclaim_quest_half", 2, 1.4))
            for m in re.finditer(r"(?<=[\u4e00-\u9fff？])？", line):
                if not overlaps_protected(m.start(), m.end(), protected):
                    candidates.append(Candidate(idx, m.start(), m.end(), "？", "?", "punct_exclaim_quest_half", 2, 1.4))

            # 9. Verified adverbial 地 -> 的
            for phrase in DE_DI_PHRASES:
                for m in re.finditer(re.escape(phrase), line):
                    if not overlaps_protected(m.start(), m.end(), protected):
                        new_phrase = phrase[:-1] + "的"
                        candidates.append(Candidate(idx, m.start(), m.end(), phrase, new_phrase, "de_di_swap", 2, 1.6))

            # 10. Curated phrase-level IME slip pairs
            for old, new in IME_SLIP_PAIRS:
                for m in re.finditer(re.escape(old), line):
                    if not overlaps_protected(m.start(), m.end(), protected):
                        candidates.append(Candidate(idx, m.start(), m.end(), old, new, "ime_slip_phrase", 2, 1.2))

            # 11. Drop closing quote on standalone dialogue line (book/social only)
            if genre in ("book", "social") and stripped.startswith("“") and stripped.endswith("”"):
                if stripped.count("“") == 1 and stripped.count("”") == 1:
                    pos = line.rfind("”")
                    if pos > 0 and not overlaps_protected(pos, pos + 1, protected):
                        candidates.append(Candidate(idx, pos, pos + 1, "”", "", "drop_closing_quote", 2, 1.0))

    return candidates


def select_candidates(
    candidates: List[Candidate],
    total_units: int,
    level: str,
    density_per_1k: Optional[float],
    seed: Optional[int],
) -> List[Candidate]:
    """Select a balanced, non-clumping subset of candidates within safe dosage caps."""
    if not candidates or total_units == 0:
        return []

    rng = random.Random(seed)

    if density_per_1k is not None:
        target = max(1, round(total_units / 1000.0 * density_per_1k))
    else:
        if level == "stealth":
            # ~8 edits per 1,000 units; at least 2-3 for short 150-300 char snippets
            target = max(2 if total_units >= 60 else 1, round(total_units / 1000.0 * 8.0))
        else:
            # strong: ~12 edits per 1,000 units; at least 3-4 for short snippets
            target = max(3 if total_units >= 60 else 1, round(total_units / 1000.0 * 12.0))

    # Hard caps to prevent abstract/over-degraded output
    tier2_word_cap = max(1, round(total_units / 1000.0 * 3.0)) if level == "strong" else 0
    quote_drop_cap = min(2, max(1, total_units // 1000)) if level == "strong" else 0
    min_gap = 25 if total_units < 400 else 45

    pool = list(candidates)
    selected: List[Candidate] = []
    rule_counts: Dict[str, int] = {}
    tier2_word_used = 0
    quote_drop_used = 0

    # Iterative weighted sampling with diversity penalty & spatial anti-clumping
    while len(selected) < target and pool:
        weights = []
        valid_pool = []
        for c in pool:
            # Enforce caps
            if c.rule in ("de_di_swap", "ime_slip_phrase") and tier2_word_used >= tier2_word_cap:
                continue
            if c.rule == "drop_closing_quote" and quote_drop_used >= quote_drop_cap:
                continue

            # Enforce non-overlap & anti-clumping on same line
            too_close = False
            for s in selected:
                if s.line_idx == c.line_idx:
                    if not (c.end <= s.start or c.start >= s.end):
                        too_close = True
                        break
                    if abs(c.start - s.start) < min_gap:
                        too_close = True
                        break
            if too_close:
                continue

            # Diversity bonus: down-weight rules already picked frequently
            used = rule_counts.get(c.rule, 0)
            w = c.weight / (1.0 + 0.85 * used)
            valid_pool.append(c)
            weights.append(w)

        if not valid_pool:
            break

        chosen = rng.choices(valid_pool, weights=weights, k=1)[0]
        selected.append(chosen)
        rule_counts[chosen.rule] = rule_counts.get(chosen.rule, 0) + 1
        if chosen.rule in ("de_di_swap", "ime_slip_phrase"):
            tier2_word_used += 1
        if chosen.rule == "drop_closing_quote":
            quote_drop_used += 1
        pool = [c for c in valid_pool if c is not chosen]

    return selected


def apply_edits(lines: List[str], selected: List[Candidate]) -> Tuple[List[str], List[AppliedEdit]]:
    """Apply selected edits safely from right to left per line and record before/after context."""
    by_line: Dict[int, List[Candidate]] = {}
    for c in selected:
        by_line.setdefault(c.line_idx, []).append(c)

    new_lines = list(lines)
    applied: List[AppliedEdit] = []

    for line_idx in sorted(by_line.keys()):
        orig_line = lines[line_idx]
        # Apply from right to left so character offsets stay valid
        edits_on_line = sorted(by_line[line_idx], key=lambda x: x.start, reverse=True)
        curr_line = orig_line
        line_records: List[AppliedEdit] = []

        for c in edits_on_line:
            ctx_l = max(0, c.start - 10)
            ctx_r = min(len(orig_line), c.end + 10)
            ctx_before = orig_line[ctx_l:ctx_r].strip()
            ctx_after = (orig_line[ctx_l:c.start] + c.after + orig_line[c.end:ctx_r]).strip()
            curr_line = curr_line[:c.start] + c.after + curr_line[c.end:]
            line_records.append(
                AppliedEdit(
                    line_no=line_idx + 1,
                    rule=c.rule,
                    tier=c.tier,
                    before=c.before,
                    after=c.after if c.after != "" else "(删除)",
                    context_before=ctx_before,
                    context_after=ctx_after,
                )
            )

        new_lines[line_idx] = curr_line
        applied.extend(reversed(line_records))

    return new_lines, applied


def format_markdown_report(
    applied: List[AppliedEdit], level: str, genre: str, total_units: int, seed: Optional[int]
) -> str:
    lines = [
        f"## 表层人类化扰动改动清单 (`anti_detect={level}`, `genre={genre}`)",
        "",
        f"- 文本规模：约 `{total_units}` 字/词",
        f"- 实际注入：`{len(applied)}` 处" + (f"（随机种子：`{seed}`）" if seed is not None else ""),
        "",
    ]
    if not applied:
        lines.append("未找到可安全注入的候选位置（或文本全部位于保护区内）。")
        return "\n".join(lines)

    lines.append("| 行号 | 规则类别 | 改动 | 原文片段 | 改后片段 |")
    lines.append("| :---: | :--- | :---: | :--- | :--- |")
    for e in applied:
        before_disp = f"`{e.before}`"
        after_disp = f"`{e.after}`" if e.after != "(删除)" else "*(删除)*"
        cb = e.context_before.replace("|", "\\|")
        ca = e.context_after.replace("|", "\\|")
        lines.append(f"| L{e.line_no} | `{e.rule}` | {before_disp} → {after_disp} | {cb} | {ca} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Apply controllable, protection-aware anti-AI-detection surface perturbations."
    )
    parser.add_argument("--input", required=True, help="Path to input text/markdown file")
    parser.add_argument("--output", help="Path to write modified text (defaults to stdout)")
    parser.add_argument(
        "--level",
        choices=["stealth", "strong"],
        default="stealth",
        help="Perturbation tier: stealth (low-impact punctuation/spacing) or strong (+ mild human typing habits)",
    )
    parser.add_argument(
        "--genre",
        choices=["article", "book", "social", "academic"],
        default="article",
        help="Document genre for safety guardrails (default: article)",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=None,
        help="Optional override for edits per 1,000 units",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducibility")
    parser.add_argument("--report", help="Optional path to write Markdown change log")
    parser.add_argument("--force-academic", action="store_true", help="Explicitly allow strong mode on academic text")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout (use with --output)")
    args = parser.parse_args()

    if args.genre == "academic" and args.level == "strong" and not args.force_academic:
        print(
            "Error: `strong` mode is blocked for `academic` genre to protect format/grading compliance. "
            "Use `safe` (LLM-only), `stealth`, or pass --force-academic after user confirmation.",
            file=sys.stderr,
        )
        return 3

    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"Error: input file not found: {in_path}", file=sys.stderr)
        return 2

    raw_text = in_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines(keepends=False)
    total_units = len(UNIT_TOKEN_RE.findall(raw_text))

    candidates = collect_candidates(lines, args.level, args.genre)
    selected = select_candidates(candidates, total_units, args.level, args.density, args.seed)
    new_lines, applied = apply_edits(lines, selected)
    new_text = "\n".join(new_lines) + ("\n" if raw_text.endswith("\n") else "")

    if args.output:
        Path(args.output).write_text(new_text, encoding="utf-8")
    elif not args.json:
        sys.stdout.write(new_text)

    report_md = format_markdown_report(applied, args.level, args.genre, total_units, args.seed)
    if args.report:
        Path(args.report).write_text(report_md + "\n", encoding="utf-8")

    if args.json:
        summary = {
            "level": args.level,
            "genre": args.genre,
            "total_units": total_units,
            "candidate_count": len(candidates),
            "applied_count": len(applied),
            "edits": [asdict(e) for e in applied],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.output:
        print(report_md)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
