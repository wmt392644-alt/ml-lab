# -*- coding: utf-8 -*-
"""一键运行实验四：训练与评估 8 个机器学习算法，保存结果、生成图表与 HTML 报告。"""
import argparse
import contextlib
import io
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)
NOTICE = "本实验数据为课堂合成/自编教学数据，结论只描述本次小规模实验。"


def save_json(result, filename="results.json"):
    path = OUTPUTS / filename
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description="第 5 章 · 机器学习实验")
    parser.add_argument("--all", action="store_true",
                        help="跑全部实验 + 生成图表 + HTML 报告")
    parser.add_argument("--no-charts", action="store_true", help="跳过 matplotlib 图表")
    args = parser.parse_args()

    from src import experiments
    log = io.StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(log):
        result = experiments.run_all(verbose=True)
    elapsed = time.perf_counter() - started
    text = log.getvalue()
    print(text)
    print("全部实验完成，用时 %.1f 秒。" % elapsed)
    print("结果已写入：", save_json(result))

    if args.all:
        if not args.no_charts:
            try:
                import charts
                charts.make_all(result, terminal_log="机器学习实验 · 8 个算法\n" + text)
            except ImportError as error:
                print("跳过图表（需要 matplotlib）：", error)
        try:
            import report_html
            print("HTML 报告：", report_html.build(result))
        except Exception as error:  # noqa: BLE001
            print("HTML 报告生成失败：", error)
    else:
        print("提示：加 --all 可以一次生成图表和 HTML 报告。")


if __name__ == "__main__":
    main()
