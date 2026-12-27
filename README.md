# polyglot-rewriter

无字数上限的深度文本改写、反 AI 检测（过朱雀/降 AIGC 率）与多语言母语化创译 Agent Skill。

## 核心能力
- **覆盖四大文体**：文章（`article`）、论文（`academic`）、书籍/网文章节（`book`）、社交媒体帖子（`social`）。
- **无输入字数上限**：支持任意长度长文自动语义分块 + 全局术语表/事实锚点锁定。
- **三轨创作模式（`mode`）**：`faithful`（忠实降重/母语化创译，默认）、`original`（X 2026 原创内容奖励 / 公众号防搬运深度二创与多源合成）、`quote`（轻量 Quote 引用短评）。
- **跨语种防搬运量化预检（`repost_audit.py`）**：Layer A 零依赖静态扫描（拦截 `twimg` 原图/动图外链、搬运署名头、“导读+译文”拼盘、实体指纹重合）+ Layer B 本地免费多语言向量矩阵（支持 `fastembed` / `ollama bge-m3` / `sentence-transformers`，计算段落 MaxSim 热区与结构顺序单调性 Spearman ρ）。
- **结构级深度降重**：通过“语义脱壳 → 结构重构 → 量化自检”消除抄袭风险，内置零依赖 Python 脚本 `diff_metrics.py` 计算 4-gram/5-gram 重合率、最长连续重合片段与句长波动（Burstiness）。
- **反 AI 检测模式（`anti_detect`）**：提供 `safe` / `stealth` / `strong` / `patch` 四档，结合「LLM 语义与结构随机池」+「脚本可控表层扰动（带 Markdown/代码/数据/引用安全区保护与论文护栏）」，兼顾过检率与可读性。
- **全 Skill 显式改动对比（`show_diff`）**：所有模式均支持可视化对比（轻度改动渲染行内 diff，深度重构渲染逐段对照，长文输出 `.diff.md` 报告），让每一处改动透明可核查。
- **多语言母语化创译**：深度内置 **英语、日语、繁体中文（含台湾/港澳地域用词本土化）、简体中文** 的去翻译腔与地道表达规则，同时支持其他任意语种。
- **支持粘贴文本 & 本地文件**：可直接处理 `.md` / `.txt` 文件并输出新文件（不覆盖源文件）。

## 目录结构
```text
polyglot-rewriter/
├── SKILL.md                             # Skill 核心指令、三轨模式与工作流
├── references/
│   ├── anti-repost-guide.md             # 跨语种防搬运原创重构协议、增量配比与零虚构红线
│   ├── genres.md                        # 文章 / 论文 / 书籍 / 社媒（含 X 2026 原创奖励）文体规范
│   ├── rewrite-techniques.md            # L1/L2/L3 降重标准与 8 大重构手法
│   ├── anti-detect-guide.md             # 反 AI 检测双层架构、随机改写池与安全黑名单
│   └── localization-guides.md           # 英 / 日 / 繁中 / 简中及多语言地道化指南
└── scripts/
    ├── repost_audit.py                  # 跨语种防搬运预检（静态规则 + 跨语种向量分段矩阵 + Spearman ρ）
    ├── diff_metrics.py                  # 同语种量化自检、句长波动评估与显式改动对比
    └── humanize_noise.py                # 带安全区保护的可控表层人类化扰动脚本
```

## 本地跨语种向量预检快速运行
```bash
# 仅跑零依赖 Layer A 静态规则检查
python3 polyglot-rewriter/scripts/repost_audit.py --source orig_en.md --target draft_zh.md --backend none

# 启用本地免费多语言向量矩阵（推荐，首次运行自动下载约 1.1GB ONNX 模型并本地缓存，后续几秒出结果）
uv run --python 3.12 --with fastembed python3 polyglot-rewriter/scripts/repost_audit.py \
  --source orig_en.md --target draft_zh.md --backend fastembed --report audit.md
```

## 安装到全局 Skills（Antigravity）
将 `polyglot-rewriter` 软链接或复制到全局 skills 目录即可在所有项目中使用：

```bash
ln -s /Users/liulei/projects/rewrite-skill/polyglot-rewriter ~/.gemini/config/skills/polyglot-rewriter
```
