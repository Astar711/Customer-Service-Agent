"""Batch answer question_public.csv with the local agent and output a submission CSV.

使用方法：
========

基本用法（处理前 100 个问题）：
    python scripts/batch_answer_questions.py

指定问题 ID 运行（逗号分隔）：
    python scripts/batch_answer_questions.py --ids 190,191,196,198

调试模式（单文件输出，含问题+回答+提示词）：
    python scripts/batch_answer_questions.py --debug --ids 65,66,67

评分模式（回答完成后由 LLM 对每题打分 1-5 并输出评价）：
    python scripts/batch_answer_questions.py --eval --debug --ids 65,66,67

随机采样 5 个问题（指定随机种子）：
    python scripts/batch_answer_questions.py --random-sample --sample-size 5 --seed 60

处理指定范围：
    python scripts/batch_answer_questions.py --start 100 --limit 50

静默模式 + 评分：
    python scripts/batch_answer_questions.py --quiet --eval --limit 50

主要参数说明：
============
--input: 输入问题 CSV 文件路径（默认：question_public.csv）
--output: 输出提交 CSV 文件路径（默认：submission.csv）
--ids: 指定要处理的问题 ID 列表，逗号分隔（如 --ids 190,191,198）
--limit: 最大处理问题数量（默认：100）
--start: 起始索引（0-based，默认：0）
--random-sample: 随机采样问题而非按顺序处理
--sample-size: 随机采样时的问题数量（默认：10）
--seed: 随机种子，用于复现采样结果
--quiet: 减少日志输出噪音
--append: 追加到已有输出文件而非覆盖
--debug: 调试模式，输出单个 CSV（id, question, ret, prompt 四列合一）
--eval: 评分模式，LLM 对每题打分（1-5），输出 eval.csv（id, score, comment, issue）

输出说明：
========
程序会在 output_{timestamp}/ 目录下生成文件：
- submission.csv: 提交文件（id, ret）
- info-submission.csv: 调试信息文件（id, question, prompt）
--debug 模式：debug.csv（id, question, ret, prompt 四列合一）
--eval 模式：eval.csv（id, score, comment, issue, question, ret）
"""
from __future__ import annotations

import argparse
import ast
import csv
import logging
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

# Ensure project root is on sys.path for direct execution.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from service.chat_service import ChatService
from utils.logger_handler import logger


STRICT_CLEAN_PATTERN = re.compile(r"[^\x20-\x7E\n\r\t\u4e00-\u9fa5\u3000-\u303F\uFF00-\uFFEF\u25B2\u25BC\u25C0\u25B6\u25B3\u25BD\u25CF\u2605\u2606\u25A0\u25A1\u25C6\u25C7\u2022\u2023\u00D7]+")


def clean_text(text: str) -> str:
    """清理文本中的无效字符，保留重要的特殊符号
    
    保留的字符范围：
    - \x20-\x7E: 基本ASCII字符（空格到~）
    - \n\r\t: 换行符、回车符、制表符
    - \u4e00-\u9fa5: 中文汉字
    - \u3000-\u303F: 中文标点符号（全角符号）
    - \uFF00-\uFFEF: 全角ASCII字符
    - \u25B2\u25BC\u25C0\u25B6: 实心三角形方向符号 ▲ ▼ ◀ ▶
    - \u25B3\u25BD: 空心三角形方向符号 △ ▽
    - \u25CF\u2605\u2606: 圆形和星形符号 ● ★ ☆
    - \u25A0\u25A1\u25C6\u25C7: 方形和菱形符号 ■ □ ◆ ◇
    - \u2022\u2023: 项目符号 • ‣
    - \u00D7: 乘号 ×
    """
    return STRICT_CLEAN_PATTERN.sub("", text)


def normalize_question(text: str) -> str:
    """归一化问题，处理引号和多余字符"""
    cleaned = text.strip()
    
    # 统一替换所有引号为标准双引号
    QUOTES = ['"', '"', '"', '"', '「', '」', '『', '』', "'", "'"]
    for q in QUOTES:
        cleaned = cleaned.replace(q, '"')
    
    # 处理多个连续引号："""""""" → ""
    cleaned = re.sub(r'"+', '"', cleaned)
    
    # 提取所有引号内的内容
    parts = []
    temp_text = cleaned
    while True:
        start = temp_text.find('"')
        if start == -1:
            if temp_text.strip():
                parts.append(temp_text.strip())
            break
        
        end = temp_text.find('"', start + 1)
        if end == -1:
            if temp_text.strip():
                parts.append(temp_text.strip())
            break
        
        content = temp_text[start + 1:end].strip()
        if content:
            parts.append(content)
        
        temp_text = temp_text[end + 1:].strip()
    
    if parts:
        # 检查是否所有部分都是独立疑问句
        all_questions = all(p.endswith('？') or p.endswith('?') for p in parts)
        
        if len(parts) > 1 and all_questions:
            # 多个独立疑问句，用换行分隔
            merged = '\n'.join(p.rstrip('？?').strip() + '？' for p in parts)
            return merged
        elif len(parts) > 1:
            # 多个片段，用逗号连接
            merged = '，'.join(parts)
            merged = re.sub(r'[，,]+', '，', merged).strip('，')
            return merged
        else:
            return parts[0]
    
    # 如果没有匹配到引号内容，直接清理首尾引号
    if cleaned.startswith('"') and cleaned.endswith('"'):
        cleaned = cleaned[1:-1].strip()
    
    return cleaned


def read_questions(path: Path) -> list[dict[str, str]]:
    """读取问题列表，自动合并同一id的多行问题"""
    # 先按 id 分组收集所有问题
    id_to_questions: dict[str, list[str]] = {}
    
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("id") or not row.get("question"):
                continue
            qid = row["id"].strip()
            question = normalize_question(row["question"])
            if question:
                if qid not in id_to_questions:
                    id_to_questions[qid] = []
                id_to_questions[qid].append(question)
    
    # 合并同一 id 的所有问题
    rows: list[dict[str, str]] = []
    for qid in sorted(id_to_questions.keys(), key=int):
        questions = id_to_questions[qid]
        # 合并为一个问题字符串（用换行分隔，保持问题独立性）
        merged_question = "\n".join(questions)
        rows.append({
            "id": qid,
            "question": merged_question,
        })
    
    return rows


def write_submission_header(path: Path, append: bool = False) -> csv.writer:
    """写入CSV表头并返回writer对象"""
    mode = "a" if append else "w"
    f = path.open(mode, encoding="utf-8-sig", newline="")
    writer = csv.writer(f)
    if not append:
        writer.writerow(["id", "ret"])
    return writer, f

def write_submission_row(writer: csv.writer, row: dict[str, str], file) -> None:
    """立即写入一行数据并刷新到磁盘"""
    writer.writerow([row["id"], row.get("ret", "")])
    file.flush()

def write_info_submission_header(path: Path, append: bool = False) -> csv.writer:
    """写入调试信息CSV表头并返回writer对象"""
    mode = "a" if append else "w"
    f = path.open(mode, encoding="utf-8-sig", newline="")
    writer = csv.writer(f)
    if not append:
        writer.writerow(["id", "question", "prompt"])
    return writer, f

def write_info_submission_row(writer: csv.writer, row: dict[str, str], file) -> None:
    """立即写入一行调试信息并刷新到磁盘"""
    writer.writerow([row["id"], row.get("question", ""), row.get("prompt", "")])
    file.flush()


def evaluate_answers(results: list[dict], language: str = "Chinese") -> list[dict]:
    """使用 LLM 对每道题的回答进行 1-5 分评分和质量评价。

    评分依据：回答与检索到的参考资料的契合度（而非常识判断）。
    评分 LLM 会看到与回答 LLM 相同的检索上下文。

    Args:
        results: [{"id": ..., "question": ..., "ret": ..., "prompt": ...}, ...]
        language: 提示词语言（Chinese / English）

    Returns:
        附加了 score / comment / issue 字段的结果列表。
    """
    from model.factory import chat_model
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from pathlib import Path as _Path

    # 加载评分提示词
    prompt_dir = _Path(__file__).resolve().parents[1] / "prompts"
    if language == "English":
        tmpl_path = prompt_dir / "eval_answer_en.txt"
    else:
        tmpl_path = prompt_dir / "eval_answer.txt"
    tmpl_text = tmpl_path.read_text(encoding="utf-8")
    chain = PromptTemplate.from_template(tmpl_text) | chat_model | StrOutputParser()

    print(f"\n{'='*40}")
    print(f"[EVAL] 开始评分（{len(results)} 题）...")
    total_score = 0

    for i, r in enumerate(results, 1):
        question = r.get("question", "")
        answer = r.get("ret", "")
        prompt_str = r.get("prompt", "")

        # 从 prompt 中提取检索到的上下文
        context = ""
        try:
            d = ast.literal_eval(prompt_str)
            context = d.get("context", "")
            # 去掉图片标记，只保留文本
            context = re.sub(r"<PIC:[^>]+>", "[图]", context)
            # 截断太长的上下文（保留前 3000 字符，评分不需要全文）
            if len(context) > 3000:
                context = context[:3000] + "\n...(上下文已截断)"
        except (ValueError, SyntaxError):
            context = "(未获取到检索上下文)"

        if not answer:
            r["score"] = 0
            r["comment"] = "回答为空"
            r["issue"] = "无输出"
            continue

        try:
            raw = chain.invoke({"question": question, "answer": answer, "context": context})
            # 解析 【评分】N 行和【评价】行、【问题】行
            score_m = re.search(r"【评分】\s*(\d)", raw)
            comment_m = re.search(r"【评价】\s*(.+)", raw)
            issue_m = re.search(r"【问题】\s*(.+)", raw)
            score = int(score_m.group(1)) if score_m else 3
            comment = comment_m.group(1).strip() if comment_m else ""
            issue = issue_m.group(1).strip() if issue_m else ""
        except Exception as e:
            score = 3
            comment = f"评分异常: {e}"
            issue = ""

        r["score"] = score
        r["comment"] = comment
        r["issue"] = issue
        total_score += score
        print(f"  [{i}/{len(results)}] id={r['id']} → {score}/5  {comment[:60]}")

    avg = total_score / (len(results) * 5) if results else 0
    print(f"[EVAL] 总分: {total_score}/{len(results)*5} = {avg:.3f}")
    print(f"{'='*40}\n")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch answer question_public.csv using local agent")
    parser.add_argument(
        "--input",
        default="question_public.csv",
        help="Input question CSV path (default: question_public.csv)",
    )
    parser.add_argument(
        "--output",
        default="submission.csv",
        help="Output submission CSV path (default: submission.csv)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Max number of questions to answer (default: 100)",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start index (0-based) for slicing questions (default: 0)",
    )
    parser.add_argument(
        "--ids",
        type=str,
        default=None,
        help="Comma-separated question IDs to run (e.g. --ids 190,191,196,198)",
    )
    parser.add_argument(
        "--random-sample",
        action="store_true",
        help="Randomly sample questions instead of slicing",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10,
        help="Number of questions to sample when using --random-sample (default: 10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible sampling",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce console log noise from internal components",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing output file instead of overwriting",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: output a single CSV with id, question, answer, and prompt combined",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Evaluate answer quality using LLM scoring (1-5 per question)",
    )
    args = parser.parse_args()

    if args.quiet:
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler):
                handler.setLevel(logging.WARNING)
        # 禁用 prompt 打印
        import rag.rag_service as _rag
        _rag.print_prompt = lambda p: p

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    questions = read_questions(input_path)
    if not questions:
        print(f"[ERROR] No questions found in {input_path}")
        return 1

    # 按问题 ID 筛选（--ids 参数）
    if args.ids:
        id_set = {id_str.strip() for id_str in args.ids.split(",") if id_str.strip()}
        questions = [q for q in questions if q["id"] in id_set]
        if not questions:
            print(f"[ERROR] No questions matched the given IDs: {args.ids}")
            return 1
        matched_ids = {q["id"] for q in questions}
        missing = id_set - matched_ids
        if missing:
            print(f"[WARN] IDs not found in CSV: {', '.join(sorted(missing))}")

    if args.random_sample:
        sample_size = max(0, args.sample_size)
        if sample_size > len(questions):
            sample_size = len(questions)
        if args.seed is not None:
            random.seed(args.seed)
        slice_rows = random.sample(questions, sample_size)
    else:
        start = max(0, args.start)
        end = start + max(0, args.limit)
        slice_rows = questions[start:end]

    service = ChatService()
    count = 0

    # 创建输出文件
    # 普通模式：submission.csv（id, ret）+ info-submission.csv（id, question, prompt）
    # 调试模式：debug.csv（id, question, ret, prompt）四个字段合一
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_path.parent / f"output_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.debug:
        debug_path = output_dir / "debug.csv"
        debug_f = debug_path.open("a" if args.append else "w", encoding="utf-8-sig", newline="")
        debug_writer = csv.writer(debug_f)
        if not args.append:
            debug_writer.writerow(["id", "question", "ret", "prompt"])
    else:
        submission_path = output_dir / "submission.csv"
        info_output_path = output_dir / "info-submission.csv"
        writer, file = write_submission_header(submission_path, args.append)
        info_writer, info_file = write_info_submission_header(info_output_path, args.append)

    # 收集所有回答结果（供评分使用）
    all_results: list[dict] = []

    try:
        for idx, item in enumerate(slice_rows, start=1):
            question = item["question"]
            answer, _, prompt = service.chat(question)
            cleaned = clean_text(answer)
            row = {"id": item["id"], "ret": cleaned, "question": question, "prompt": prompt or ""}
            all_results.append(row)

            if args.debug:
                debug_writer.writerow([item["id"], question, cleaned, prompt or ""])
                debug_f.flush()
            else:
                write_submission_row(writer, row, file)
                write_info_submission_row(info_writer, row, info_file)

            count += 1
            print(f"[{idx}/{len(slice_rows)}] id={item['id']} (written)")
    finally:
        if args.debug:
            debug_f.close()
        else:
            file.close()
            info_file.close()

    # ── 评分模式 ──
    if args.eval and all_results:
        # 检测语言（以第一题的 language 为准）
        first_q = all_results[0].get("question", "")
        eval_lang = "Chinese" if any('一' <= c <= '鿿' for c in first_q) else "English"
        all_results = evaluate_answers(all_results, eval_lang)

        # 写出评分 CSV
        eval_path = output_dir / "eval.csv"
        with open(eval_path, "w", encoding="utf-8-sig", newline="") as ef:
            ew = csv.writer(ef)
            ew.writerow(["id", "score", "comment", "issue", "question", "ret"])
            for r in all_results:
                ew.writerow([r["id"], r.get("score", ""), r.get("comment", ""),
                             r.get("issue", ""), r.get("question", ""), r.get("ret", "")])
        print(f"[EVAL] Wrote eval results to {eval_path}")

    if args.debug:
        print(f"[DONE] Wrote {count} rows to {debug_path}")
    else:
        print(f"[DONE] Wrote {count} rows to {submission_path}")
        print(f"[DONE] Wrote {count} rows to {info_output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
