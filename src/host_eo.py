#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from eo_disaster_agents.agents import DisasterResponsePipeline, PipelineConfig
from eo_disaster_agents.data import EODataStore
from eo_disaster_agents.utils import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行星载灾害预警多智能体流程。")
    parser.add_argument("--data_root", default="data/demo", help="EO 数组和 manifest 所在根目录。")
    parser.add_argument("--manifest", default="data/demo/manifest.json", help="样本清单 JSON 路径。")
    parser.add_argument("--output", default="outputs/disaster_response_results.json", help="结果输出路径。")
    parser.add_argument("--sample_id", default="", help="可选：只运行单个样本 ID。")
    parser.add_argument("--baseline_all", action="store_true", help="对每个样本都运行两个专业智能体。")
    parser.add_argument("--wildfire_checkpoint", default="", help="运行 wildfire 专家时需要的火灾分割 checkpoint。")
    parser.add_argument("--flood_checkpoint", default="", help="运行 flood 专家时需要的洪水分割 checkpoint。")
    parser.add_argument("--visualization_dir", default="", help="可选：保存工具分割 mask/叠加图的目录。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datastore = EODataStore(args.data_root, args.manifest)
    pipeline = DisasterResponsePipeline(
        datastore,
        PipelineConfig(
            wildfire_checkpoint=args.wildfire_checkpoint or None,
            flood_checkpoint=args.flood_checkpoint or None,
            visualization_dir=args.visualization_dir or None,
            activate_all_specialists=args.baseline_all,
        ),
    )

    samples = [datastore.get(args.sample_id)] if args.sample_id else datastore.samples
    start_time = time.perf_counter()
    try:
        results = []
        for sample in samples:
            sample_start = time.perf_counter()
            result = pipeline.run_sample(sample)
            result["single_image_runtime_seconds"] = round(time.perf_counter() - sample_start, 3)
            results.append(result)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    agent_system_total_runtime_seconds = round(time.perf_counter() - start_time, 3)
    output = {
        "mode": "baseline_all_specialists" if args.baseline_all else "early_warning_routed",
        "result_count": len(results),
        "agent_system_total_runtime_seconds": agent_system_total_runtime_seconds,
        "results": results,
    }
    write_json(args.output, output)
    print(f"已写入 {len(results)} 条结果到 {Path(args.output).resolve()}")
    for result in results:
        print(f"{result['sample_id']} 单张图片运行时间：{result['single_image_runtime_seconds']:.3f} 秒")
    print(f"智能体系统总运行时间：{agent_system_total_runtime_seconds:.3f} 秒")


if __name__ == "__main__":
    main()
