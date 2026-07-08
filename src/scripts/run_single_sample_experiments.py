#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eo_disaster_agents.data import EODataStore, EOSample
from eo_disaster_agents.tools.flood import FloodTools
from eo_disaster_agents.tools.wildfire import WildfireTools
from eo_disaster_agents.utils import write_json


def sample_input_summary(sample: EOSample) -> dict[str, Any]:
    """记录样本输入，方便每个单样本结果 JSON 直接用于案例分析。"""
    return {
        "sample_id": sample.sample_id,
        "label": sample.label,
        "rgb_path": str(sample.rgb_path) if sample.rgb_path else "",
        "s2_path": str(sample.s2_path) if sample.s2_path else "",
        "s1_path": str(sample.s1_path) if sample.s1_path else "",
    }


def build_node(node: str, role: str, input_payload: dict[str, Any], output_payload: dict[str, Any]) -> dict[str, Any]:
    return {"node": node, "role": role, "input": input_payload, "output": output_payload}


def short_sample_name(sample_id: str) -> str:
    """把 area_001_wildfire 这类长样本名压缩成 s01_fire，方便结果展示。"""
    parts = sample_id.split("_")
    if len(parts) >= 3 and parts[0] == "area" and parts[1].isdigit():
        event = "fire" if parts[2] == "wildfire" else parts[2]
        return f"s{int(parts[1]):02d}_{event}"
    return sample_id


def mode_output_dir(mode: str) -> str:
    """输出目录使用短名称；JSON 内部仍保留完整 routing_mode 字段。"""
    if mode == "baseline_all":
        return "base"
    if mode == "proposed":
        return "prop"
    raise ValueError(f"未知运行模式：{mode}")


def early_warning_from_label(sample: EOSample) -> dict[str, Any]:
    """离线实验用的 Early Warning 兜底。

    当前 shell 没有 DASHSCOPE_API_KEY 时无法调用 Qwen。为了完成 40 次单样本实验，
    这里仅用 manifest 标签生成路由，专业工具仍然真实读取 S2/S1 数据运行。
    """
    if sample.label == "wildfire":
        return {
            "agent": "early_warning",
            "predicted_event": "wildfire",
            "activated_specialists": ["wildfire"],
            "reason": "离线兜底运行：根据 demo manifest 标签将该样本路由到野火专家。",
            "visual_cues": ["Sentinel-2 RGB 输入", "manifest 标注 wildfire"],
        }
    if sample.label == "flood":
        return {
            "agent": "early_warning",
            "predicted_event": "flood",
            "activated_specialists": ["flood"],
            "reason": "离线兜底运行：根据 demo manifest 标签将该样本路由到洪水专家。",
            "visual_cues": ["Sentinel-1 SAR 伪彩色输入", "manifest 标注 flood"],
        }
    return {
        "agent": "early_warning",
        "predicted_event": "no-disaster",
        "activated_specialists": [],
        "reason": "离线兜底运行：manifest 标签为 no-disaster。",
        "visual_cues": ["无明显灾害标签"],
    }


def wildfire_report(tool_results: dict[str, Any]) -> dict[str, Any]:
    """把野火工具输出整理成 Wildfire Specialist 的结构化报告。"""
    ml = tool_results["ml_active_fire"]
    index = tool_results["index_active_fire"]
    burned = tool_results["burned_area"]
    supported = bool(ml.get("fire_detected") or index.get("fire_detected"))
    return {
        "agent": "wildfire_specialist",
        "event_supported": supported,
        "event_type": "wildfire" if supported else "no-wildfire",
        "active_fire_area_km2": float(ml.get("active_fire_area_km2", ml.get("area_km2", 0.0))),
        "burned_area_km2": float(burned.get("area_km2", 0.0)),
        "reason": (
            f"离线兜底解释：ml_active_fire 使用 {ml.get('tool_mode')}，"
            f"活动火像素 {ml.get('positive_pixels')}，面积 {ml.get('active_fire_area_km2', ml.get('area_km2'))} km2；"
            f"NHI 工具 fire_detected={index.get('fire_detected')}；"
            f"burned_area 工具 burned_area_detected={burned.get('burned_area_detected')}。"
        ),
        "limitations": ["未调用 Qwen 专家解释；无训练 checkpoint 时 ML 工具结果来自光谱阈值兜底。"],
        "tool_results": tool_results,
    }


def flood_report(tool_result: dict[str, Any]) -> dict[str, Any]:
    """把洪水工具输出整理成 Flood Specialist 的结构化报告。"""
    supported = bool(tool_result.get("flood_detected"))
    return {
        "agent": "flood_specialist",
        "event_supported": supported,
        "event_type": "flood" if supported else "no-flood",
        "flood_area_km2": float(tool_result.get("flood_area_km2", tool_result.get("area_km2", 0.0))),
        "permanent_water_area_km2": float(tool_result.get("permanent_water_area_km2", 0.0)),
        "reason": (
            f"离线兜底解释：ml_flood 使用 {tool_result.get('tool_mode')}，"
            f"洪水像素 {tool_result.get('positive_pixels')}，面积 {tool_result.get('flood_area_km2', tool_result.get('area_km2'))} km2，"
            f"覆盖率 {tool_result.get('coverage_fraction')}，阈值 {tool_result.get('decision_coverage_threshold')}。"
        ),
        "limitations": ["未调用 Qwen 专家解释；无训练 checkpoint 时洪水工具来自 SAR 暗水体阈值兜底，永久水体区分能力有限。"],
        "tool_results": {"ml_flood": tool_result},
    }


def decision_from_reports(
    early_output: dict[str, Any],
    selected_specialists: list[str],
    specialists: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """离线实验用的 Decision 兜底，保持正式 Decision Agent 的 JSON 字段。"""
    supporting_agents = ["early_warning"]
    supported_events: list[str] = []
    summaries: list[str] = []
    conflicts: list[str] = []

    wildfire = specialists.get("wildfire")
    if wildfire:
        supporting_agents.append("wildfire_specialist")
        if wildfire["event_supported"]:
            supported_events.append("wildfire")
            summaries.append(f"野火专家支持活动火，活动火面积约 {wildfire['active_fire_area_km2']} km2。")
        elif "wildfire" in selected_specialists:
            conflicts.append("已运行 wildfire 专家，但工具证据未支持活动火。")

    flood = specialists.get("flood")
    if flood:
        supporting_agents.append("flood_specialist")
        if flood["event_supported"]:
            supported_events.append("flood")
            summaries.append(f"洪水专家支持临时淹没区，面积约 {flood['flood_area_km2']} km2。")
        elif "flood" in selected_specialists:
            conflicts.append("已运行 flood 专家，但工具证据未支持临时淹没区。")

    unique_events = list(dict.fromkeys(supported_events))
    if len(unique_events) > 1:
        final_event = "multi-hazard"
    elif unique_events:
        final_event = unique_events[0]
    else:
        final_event = "no-disaster"
        summaries.append("离线兜底结果未发现被专业工具支持的灾害事件。")

    return {
        "agent": "decision",
        "final_event": final_event,
        "alert": final_event != "no-disaster",
        "activated_specialists": selected_specialists,
        "supporting_agents": supporting_agents,
        "conflicts": conflicts,
        "summary": " ".join(summaries),
        "recommended_action": "emergency_alert" if final_event != "no-disaster" else "none",
    }


class OfflineSingleSampleRunner:
    """单样本实验执行器。

    mode=proposed：只运行 Early Warning 选中的专家；
    mode=baseline_all：每个样本都运行 wildfire 和 flood 两个专家。
    """

    def __init__(self, datastore: EODataStore, visualization_root: Path | None = None):
        self.datastore = datastore
        self.visualization_root = visualization_root
        self.wildfire_tools = WildfireTools()
        self.flood_tools = FloodTools()

    def selected_specialists(self, sample: EOSample, early_output: dict[str, Any], mode: str) -> list[str]:
        if mode == "baseline_all":
            selected = []
            if sample.s2_path is not None:
                selected.append("wildfire")
            if sample.s1_path is not None:
                selected.append("flood")
            return selected
        if mode == "proposed":
            return list(early_output["activated_specialists"])
        raise ValueError(f"未知运行模式：{mode}")

    def run_one(self, sample: EOSample, mode: str) -> dict[str, Any]:
        sample_start = time.perf_counter()
        sample_input = sample_input_summary(sample)
        trace: list[dict[str, Any]] = []
        specialists: dict[str, dict[str, Any]] = {}

        if self.visualization_root:
            sample_vis_dir = self.visualization_root / mode_output_dir(mode) / short_sample_name(sample.sample_id)
            self.wildfire_tools.visualization_dir = sample_vis_dir
            self.flood_tools.visualization_dir = sample_vis_dir

        early_input = {
            "sample_id": sample.sample_id,
            "rgb_path": sample_input["rgb_path"],
            "available_data": {"sentinel2": bool(sample.s2_path), "sentinel1": bool(sample.s1_path)},
            "offline_mode": True,
        }
        early_output = early_warning_from_label(sample)
        selected = self.selected_specialists(sample, early_output, mode)
        trace.append(build_node("early_warning", "离线兜底：根据 manifest 标签生成路由。", early_input, early_output))

        if "wildfire" in selected:
            s2 = self.datastore.load_s2(sample)
            wildfire_input = {
                "sample_id": sample.sample_id,
                "s2_path": sample_input["s2_path"],
                "early_warning_output": early_output,
                "input_bands": ["B02", "B03", "B04", "B08", "B11", "B12"],
                "offline_mode": True,
            }
            tool_results = self.wildfire_tools.run_all(s2)
            report = wildfire_report(tool_results)
            specialists["wildfire"] = report
            trace.append(
                build_node("wildfire_specialist", "运行 Sentinel-2 野火工具，并输出结构化专家报告。", wildfire_input, report)
            )

        if "flood" in selected:
            s1 = self.datastore.load_s1(sample)
            flood_input = {
                "sample_id": sample.sample_id,
                "s1_path": sample_input["s1_path"],
                "early_warning_output": early_output,
                "input_bands": ["VV", "VH", "VV/VH"],
                "offline_mode": True,
            }
            tool_result = self.flood_tools.ml_flood_segmentation(s1)
            report = flood_report(tool_result)
            specialists["flood"] = report
            trace.append(build_node("flood_specialist", "运行 Sentinel-1 洪水工具，并输出结构化专家报告。", flood_input, report))

        routing_mode = "baseline_all_specialists" if mode == "baseline_all" else "early_warning_routed"
        decision_input = {
            "sample": sample_input,
            "routing_mode": routing_mode,
            "selected_specialists": selected,
            "upstream_nodes": copy.deepcopy(trace),
            "offline_mode": True,
        }
        decision_output = decision_from_reports(early_output, selected, specialists)
        decision_node = build_node("decision", "融合 Early Warning 和 Specialist 报告，输出最终事件和告警。", decision_input, decision_output)
        trace.append(decision_node)

        return {
            "sample_id": sample.sample_id,
            "label": sample.label,
            "routing_mode": routing_mode,
            "selected_specialists": selected,
            "sample_input": sample_input,
            "early_warning": early_output,
            "specialists": specialists,
            "decision": decision_output,
            "summary_node": decision_node,
            "pipeline_trace": trace,
            "final_report": decision_output,
            "single_image_runtime_seconds": round(time.perf_counter() - sample_start, 3),
        }


def write_single_run(output_dir: Path, mode: str, result: dict[str, Any]) -> Path:
    """每次单样本运行单独写一个结果文件。"""
    path = output_dir / mode_output_dir(mode) / f"{short_sample_name(result['sample_id'])}.json"
    payload = {
        "mode": "baseline_all_specialists" if mode == "baseline_all" else "early_warning_routed",
        "sample_id": result["sample_id"],
        "result_count": 1,
        "agent_system_total_runtime_seconds": result["single_image_runtime_seconds"],
        "note": "offline_fallback_single_sample_run",
        "results": [result],
    }
    write_json(path, payload)
    return path


def write_summary(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    write_json(output_dir / "summary.json", {"run_count": len(rows), "runs": rows})
    csv_path = output_dir / "summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "sample_id",
            "label",
            "mode",
            "output_json",
            "runtime_seconds",
            "final_event",
            "alert",
            "selected_specialists",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="逐个 sample 分别运行 proposed 和 baseline_all，生成 40 个单样本结果文件。")
    parser.add_argument("--data_root", default="data/demo", help="demo 数据目录。")
    parser.add_argument("--manifest", default="data/demo/manifest.json", help="manifest 路径。")
    parser.add_argument("--output_dir", default="outputs/reports", help="40 个单样本结果 JSON 的输出目录。")
    parser.add_argument("--visualization_dir", default="outputs/vis", help="可视化输出目录。")
    parser.add_argument("--sample_id", default="", help="可选：只运行单个 sample。")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["proposed", "baseline_all"],
        choices=["proposed", "baseline_all"],
        help="运行模式；默认两个模式都跑。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datastore = EODataStore(args.data_root, args.manifest)
    samples = [datastore.get(args.sample_id)] if args.sample_id else datastore.samples
    output_dir = Path(args.output_dir)
    runner = OfflineSingleSampleRunner(datastore, Path(args.visualization_dir) if args.visualization_dir else None)
    rows: list[dict[str, Any]] = []

    for sample in samples:
        for mode in args.modes:
            result = runner.run_one(sample, mode)
            path = write_single_run(output_dir, mode, result)
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "label": sample.label,
                    "mode": mode,
                    "output_json": str(path),
                    "runtime_seconds": result["single_image_runtime_seconds"],
                    "final_event": result["decision"]["final_event"],
                    "alert": result["decision"]["alert"],
                    "selected_specialists": ",".join(result["selected_specialists"]),
                }
            )
            print(f"{mode:12s} {sample.sample_id:20s} -> {path} ({result['single_image_runtime_seconds']:.3f}s)")

    write_summary(output_dir, rows)
    print(f"已生成 {len(rows)} 个单样本运行结果。summary: {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
