"""评估脚本：对指定 output 文件夹中的回答进行多维度 LLM 评分。

用法：
    python scripts/eval_output.py output_20260618_125939

评分维度：检索相关性、忠实度、完整性、图片匹配、总体（各1-5分）。
输出 eval.csv（每题详情）+ eval_summary.txt（汇总报告）。
"""

用法：
    python scripts/eval_output.py output_20260618_125939

输出：
    - 命令行打印每题评分 + 汇总统计
    - output_xxx/eval.csv  每题详细评分
    - output_xxx/eval_summary.txt  评估总结报告
"""
import ast
import csv
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ═══════════════════════════ 配置 ═══════════════════════════
CONTEXT_MAX_LEN = 3000  # 传给评分 LLM 的上下文最大字符数


# ═══════════════════════════ 核心函数 ═══════════════════════════

def load_data(folder: Path) -> list[dict]:
    """从 output 文件夹加载 submission 和 info-submission，合并为统一的记录列表。

    Returns:
        [{"id": ..., "question": ..., "ret": ..., "prompt": ..., "language": ...}, ...]
    """
    sub_path = folder / "submission.csv"
    info_path = folder / "info-submission.csv"

    if not sub_path.exists():
        raise FileNotFoundError(f"未找到 submission.csv: {sub_path}")
    if not info_path.exists():
        raise FileNotFoundError(f"未找到 info-submission.csv: {info_path}")

    # 读 submission
    with open(sub_path, "r", encoding="utf-8-sig") as f:
        subs = {row["id"]: row for row in csv.DictReader(f)}

    # 读 info-submission
    with open(info_path, "r", encoding="utf-8-sig") as f:
        infos = {row["id"]: row for row in csv.DictReader(f)}

    # 合并
    records = []
    for qid in sorted(subs.keys(), key=int):
        sub = subs[qid]
        info = infos.get(qid, {})
        records.append({
            "id": qid,
            "question": info.get("question", ""),
            "ret": sub.get("ret", ""),
            "prompt": info.get("prompt", ""),
            "language": "",
        })
    return records


def is_product_question(record: dict) -> bool:
    """判断是否为产品问题（有检索到的知识块上下文）"""
    prompt_str = record.get("prompt", "")
    try:
        d = ast.literal_eval(prompt_str)
        ctx = d.get("context", "")
    except (ValueError, SyntaxError):
        return False
    return "─── 【Top" in ctx


def extract_context(prompt_str: str, max_len: int = CONTEXT_MAX_LEN) -> str:
    """从 prompt 字符串中提取简化的检索上下文"""
    try:
        d = ast.literal_eval(prompt_str)
        ctx = d.get("context", "")
    except (ValueError, SyntaxError):
        return "(无法解析上下文)"

    # 去掉图片标记和块框架
    ctx = re.sub(r"<PIC:[^>]+>", "[图]", ctx)
    ctx = re.sub(r"─── 块结束 ───", "", ctx)

    if len(ctx) > max_len:
        ctx = ctx[:max_len] + "\n...(上下文已截断)"
    return ctx


def evaluate_one(question: str, answer: str, context: str, language: str,
                 chain) -> dict:
    """调用 LLM 对单道题进行多维度评分。

    Returns:
        {"relevance": int, "faithfulness": int, "completeness": int,
         "image_match": int, "overall": int, "comment": str, "issue": str}
    """
    if not answer.strip():
        return {"relevance": 0, "faithfulness": 0, "completeness": 0,
                "image_match": 0, "overall": 0,
                "comment": "回答为空", "issue": "无输出"}

    try:
        raw = chain.invoke({
            "question": question,
            "answer": answer,
            "context": context,
        })

        def _ext(tag: str) -> int:
            m = re.search(rf"【{tag}】\s*(\d)", raw)
            return int(m.group(1)) if m else 3

        def _ext_text(tag: str) -> str:
            m = re.search(rf"【{tag}】\s*(.+)", raw)
            return m.group(1).strip() if m else ""

        return {
            "relevance": _ext("检索相关性"),
            "faithfulness": _ext("忠实度"),
            "completeness": _ext("完整性"),
            "image_match": _ext("图片匹配"),
            "overall": _ext("总体"),
            "comment": _ext_text("评价"),
            "issue": _ext_text("问题"),
        }
    except Exception as e:
        return {"relevance": 3, "faithfulness": 3, "completeness": 3,
                "image_match": 3, "overall": 3,
                "comment": f"评分异常: {e}", "issue": ""}


def build_summary(scores: list[dict]) -> str:
    """生成评估总结报告"""
    n = len(scores)
    if n == 0:
        return "无可评估的产品问题。"

    dims = ["relevance", "faithfulness", "completeness", "image_match", "overall"]
    labels = {"relevance": "检索相关性", "faithfulness": "忠实度",
              "completeness": "完整性", "image_match": "图片匹配", "overall": "总体"}

    lines = []
    lines.append("=" * 50)
    lines.append(f"评估总结报告")
    lines.append(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"产品问题数: {n}")
    lines.append("-" * 50)

    # 各维度统计
    for dim in dims:
        vals = [s[dim] for s in scores if s[dim] > 0]
        if vals:
            avg = sum(vals) / len(vals)
            dist = {i: vals.count(i) for i in range(1, 6)}
            dist_str = "  ".join(f"{k}分:{v}题" for k, v in sorted(dist.items()))
            lines.append(f"{labels[dim]:　<10} 平均 {avg:.2f}/5   分布: {dist_str}")

    # 总体分布
    overall_vals = [s["overall"] for s in scores if s["overall"] > 0]
    avg_overall = sum(overall_vals) / len(overall_vals)
    normalized = avg_overall / 5.0
    lines.append("-" * 50)
    lines.append(f"总体均分: {avg_overall:.2f}/5  (归一化: {normalized:.3f})")
    lines.append(f"得分率: {normalized:.1%}")

    # 优秀率 / 差评率
    excellent = sum(1 for v in overall_vals if v >= 5)
    poor = sum(1 for v in overall_vals if v <= 2)
    lines.append(f"优秀率(5分): {excellent}/{n} ({100*excellent//n}%)")
    lines.append(f"差评率(1-2分): {poor}/{n} ({100*poor//n}%)")

    lines.append("=" * 50)
    return "\n".join(lines)


# ═══════════════════════════ 主函数 ═══════════════════════════

def main(folder: str):
    folder_path = Path(folder)
    if not folder_path.is_absolute():
        folder_path = PROJECT_ROOT / folder_path
    if not folder_path.is_dir():
        print(f"[ERROR] 文件夹不存在: {folder_path}")
        return 1

    print(f"📂 评估目标: {folder_path}")

    # ── 加载数据 ──
    records = load_data(folder_path)
    product_records = [r for r in records if is_product_question(r)]
    general_count = len(records) - len(product_records)
    print(f"   产品问题: {len(product_records)}  通识问题: {general_count}（跳过）")

    if not product_records:
        print("[WARN] 没有产品问题，无需评估")
        return 0

    # ── 加载评估提示词 ──
    eval_tmpl = (PROJECT_ROOT / "prompts" / "eval_multidim.txt").read_text(encoding="utf-8")
    from model.factory import chat_model
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    chain = PromptTemplate.from_template(eval_tmpl) | chat_model | StrOutputParser()

    # ── 逐题评估 ──
    all_scores = []
    eval_rows = []
    total = len(product_records)

    print(f"\n{'='*60}")
    print(f"开始逐题评估（{total} 题）...")
    print(f"{'='*60}")

    for i, r in enumerate(product_records, 1):
        ctx = extract_context(r.get("prompt", ""))
        lang = r.get("language", "Chinese")
        result = evaluate_one(r["question"], r["ret"], ctx, lang, chain)
        result["id"] = r["id"]
        all_scores.append(result)
        eval_rows.append({
            "id": r["id"],
            "relevance": result["relevance"],
            "faithfulness": result["faithfulness"],
            "completeness": result["completeness"],
            "image_match": result["image_match"],
            "overall": result["overall"],
            "comment": result["comment"],
            "issue": result["issue"],
        })
        print(f"  [{i}/{total}] id={r['id']}  "
              f"检索相关性:{result['relevance']} 忠实度:{result['faithfulness']} "
              f"完整性:{result['completeness']} 图片匹配:{result['image_match']} "
              f"总体:{result['overall']}/5")

    # ── 生成总结 ──
    summary = build_summary(all_scores)
    print(f"\n{summary}")

    # ── 写出评估文件 ──
    eval_path = folder_path / "eval.csv"
    with open(eval_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "relevance", "faithfulness", "completeness",
            "image_match", "overall", "comment", "issue",
        ])
        writer.writeheader()
        writer.writerows(eval_rows)
    print(f"\n📊 eval.csv → {eval_path}")

    summary_path = folder_path / "eval_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")
    print(f"📊 eval_summary.txt → {summary_path}")

    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python scripts/eval_output.py <output_文件夹>")
        print("示例: python scripts/eval_output.py output_20260618_125939")
        raise SystemExit(1)
    raise SystemExit(main(sys.argv[1]))
