from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .data import EODataStore, EOSample
from .llm_client import EOVisionLanguageClient
from .tools.flood import FloodTools
from .tools.wildfire import WildfireTools


EVENT_TYPES = {"wildfire", "flood", "multi-hazard", "no-disaster"}
EARLY_EVENTS = {"wildfire", "flood", "no-disaster"}
SPECIALISTS = {"wildfire", "flood"}
RECOMMENDED_ACTIONS = {"none", "monitor", "downlink_priority", "emergency_alert"}


EARLY_WARNING_SCHEMA = {
    "agent": "固定为 early_warning，说明该输出来自预警智能体。",
    "predicted_event": "预警智能体根据 RGB 快视图判断的候选事件：wildfire、flood 或 no-disaster。",
    "activated_specialists": "建议激活的专业智能体列表；只能包含 wildfire 和 flood。",
    "reason": "预警智能体对 RGB 视觉线索的简短解释。",
    "visual_cues": "最多 3 个关键视觉线索，例如烟羽、异常水体、烧毁痕迹。",
}

WILDFIRE_SCHEMA = {
    "agent": "固定为 wildfire_specialist，说明该输出来自野火专业智能体。",
    "event_supported": "专业工具是否支持存在活动野火。",
    "event_type": "wildfire 或 no-wildfire。",
    "active_fire_area_km2": "活动火/高温火点面积估计，单位平方公里。",
    "burned_area_km2": "烧毁或高温残留候选区域面积估计，单位平方公里。",
    "reason": "结合 ML 分割、NHI 指数和 BAI 工具的专业解释。",
    "limitations": "工具证据的局限性，可为空数组。",
    "tool_results": "三个野火工具的原始结构化输出，供报告展示和复核。",
}

FLOOD_SCHEMA = {
    "agent": "固定为 flood_specialist，说明该输出来自洪水专业智能体。",
    "event_supported": "专业工具是否支持存在临时洪水淹没区。",
    "event_type": "flood 或 no-flood。",
    "flood_area_km2": "临时淹没区面积估计，单位平方公里。",
    "permanent_water_area_km2": "永久水体面积估计，单位平方公里；不计入洪水。",
    "reason": "结合 SAR 分割工具输出的专业解释。",
    "limitations": "工具证据的局限性，可为空数组。",
    "tool_results": "洪水工具的原始结构化输出，供报告展示和复核。",
}

DECISION_SCHEMA = {
    "agent": "固定为 decision，说明该输出来自汇总决策智能体。",
    "final_event": "最终事件类型：wildfire、flood、multi-hazard 或 no-disaster。",
    "alert": "是否触发告警。",
    "activated_specialists": "本次链路实际运行的专业智能体。",
    "supporting_agents": "最终结论依赖的智能体证据来源。",
    "conflicts": "早期预警和专业证据之间的冲突说明，可为空数组。",
    "summary": "最终中文报告摘要，包含关键面积或证据。",
    "recommended_action": "建议动作：none、monitor、downlink_priority 或 emergency_alert。",
}


def require_fields(payload: dict[str, Any], fields: list[str], source: str) -> None:
    """检查 LLM JSON 是否包含约定字段。

    这里故意不做复杂兜底：作业展示时，JSON 结构应当稳定且可复核。
    如果模型没有按提示词返回字段，直接报错比悄悄补字段更容易发现问题。
    """
    missing = [field for field in fields if field not in payload]
    if missing:
        raise ValueError(f"{source} 输出缺少字段：{missing}")


def require_choice(value: str, allowed: set[str], field_name: str, source: str) -> str:
    """校验枚举字段，避免下游智能体收到含义不明的事件标签。"""
    text = str(value).strip()
    if text not in allowed:
        raise ValueError(f"{source}.{field_name}={text!r} 不在允许范围 {sorted(allowed)} 内")
    return text


def string_list(value: Any, field_name: str, source: str, limit: int | None = None) -> list[str]:
    """把 LLM 返回的数组字段规整为字符串数组，并校验类型。"""
    if not isinstance(value, list):
        raise ValueError(f"{source}.{field_name} 必须是数组")
    items = [str(item).strip() for item in value if str(item).strip()]
    return items[:limit] if limit else items


def bool_value(value: Any, field_name: str, source: str) -> bool:
    """读取布尔字段；只接受布尔值或明确的 true/false 字符串。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "yes", "1", "是"}:
            return True
        if text in {"false", "no", "0", "否"}:
            return False
    raise ValueError(f"{source}.{field_name} 必须是布尔值")


def float_value(value: Any, field_name: str, source: str) -> float:
    """读取面积等数值字段，并统一转为 float。"""
    try:
        return round(float(value), 4)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}.{field_name} 必须是数字") from exc


def compact_tool_results(tool_results: dict[str, Any]) -> dict[str, Any]:
    """给 LLM 的工具摘要。

    原始工具输出里包含可视化路径，适合最终展示，但不适合直接塞入提示词。
    这里仅保留判定、面积、阈值和概率等与推理相关的字段。
    """
    keep = {
        "tool",
        "tool_mode",
        "fire_detected",
        "burned_area_detected",
        "flood_detected",
        "decision",
        "positive_pixels",
        "area_km2",
        "active_fire_area_km2",
        "flood_area_km2",
        "permanent_water_area_km2",
        "coverage_fraction",
        "decision_coverage_threshold",
        "water_mask_fraction",
        "nhi_swir_max",
        "nhi_swnir_max",
        "bai_max",
        "vv_mean",
        "vh_mean",
        "max_fire_probability",
        "mean_fire_probability",
        "max_flood_probability",
        "mean_flood_probability",
        "permanent_water_pixels",
        "window_size",
        "window_stride",
        "thresholds",
        "channel_keys",
    }
    compact: dict[str, Any] = {}
    for name, payload in tool_results.items():
        compact[name] = {key: payload[key] for key in keep if isinstance(payload, dict) and key in payload}
    return compact


def specialist_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Decision Agent 使用的专业报告摘要。"""
    keys = [
        "agent",
        "event_supported",
        "event_type",
        "active_fire_area_km2",
        "burned_area_km2",
        "flood_area_km2",
        "permanent_water_area_km2",
        "reason",
        "limitations",
    ]
    return {key: report[key] for key in keys if key in report}


def sample_input_summary(sample: EOSample) -> dict[str, Any]:
    """记录样本输入路径，方便结果 JSON 直接用于报告案例展示。"""
    return {
        "sample_id": sample.sample_id,
        "label": sample.label,
        "rgb_path": str(sample.rgb_path) if sample.rgb_path else "",
        "s2_path": str(sample.s2_path) if sample.s2_path else "",
        "s1_path": str(sample.s1_path) if sample.s1_path else "",
    }


def build_node(node: str, role: str, input_payload: dict[str, Any], output_payload: dict[str, Any]) -> dict[str, Any]:
    """统一节点日志结构：每个节点都明确记录 role/input/output。"""
    return {
        "node": node,
        "role": role,
        "input": input_payload,
        "output": output_payload,
    }


@dataclass
class PipelineConfig:
    wildfire_checkpoint: str | None = None
    flood_checkpoint: str | None = None
    visualization_dir: str | None = None
    activate_all_specialists: bool = False


class EarlyWarningAgent:
    """早期预警智能体。

    职责：
    1. 读取 RGB 快视图；
    2. 判断是否疑似 wildfire、flood 或 no-disaster；
    3. 给出需要激活的专业智能体列表。

    它不负责面积估计，也不替代后续专业工具。
    """

    def __init__(self, llm: EOVisionLanguageClient | None = None):
        self.llm = llm or EOVisionLanguageClient()

    def normalize_output(self, payload: dict[str, Any]) -> dict[str, Any]:
        require_fields(payload, ["predicted_event", "activated_specialists", "reason", "visual_cues"], "EarlyWarningAgent")
        event = require_choice(payload["predicted_event"], EARLY_EVENTS, "predicted_event", "EarlyWarningAgent")
        specialists = list(dict.fromkeys(string_list(payload["activated_specialists"], "activated_specialists", "EarlyWarningAgent")))
        invalid = [name for name in specialists if name not in SPECIALISTS]
        if invalid:
            raise ValueError(f"EarlyWarningAgent.activated_specialists 包含未知专家：{invalid}")
        return {
            "agent": "early_warning",
            "predicted_event": event,
            "activated_specialists": specialists,
            "reason": str(payload["reason"]).strip(),
            "visual_cues": string_list(payload["visual_cues"], "visual_cues", "EarlyWarningAgent", limit=3),
        }

    def analyze(self, rgb_path: str | Path | None, sample_id: str) -> dict[str, Any]:
        if rgb_path is None:
            raise FileNotFoundError("Early Warning Agent 需要 rgb_preview 输入")
        if not self.llm.configured:
            raise RuntimeError("Early Warning Agent 需要 DASHSCOPE_API_KEY")
        result = self.llm.classify_rgb_scene(rgb_path, sample_id=sample_id)
        return self.normalize_output(result["json"])


class WildfireSpecialistAgent:
    """野火专家智能体。
    职责：
    1. 运行 Sentinel-2 野火工具；
    2. 解释 ML 活动火、NHI 指数和 BAI 工具结果；
    3. 输出是否支持活动野火及面积估计。
    """
    def __init__(self, tools: WildfireTools, llm: EOVisionLanguageClient):
        self.tools = tools
        self.llm = llm

    def normalize_output(self, payload: dict[str, Any], tool_results: dict[str, Any]) -> dict[str, Any]:
        require_fields(
            payload,
            ["event_supported", "event_type", "active_fire_area_km2", "burned_area_km2", "reason", "limitations"],
            "WildfireSpecialistAgent",
        )
        event_type = require_choice(payload["event_type"], {"wildfire", "no-wildfire"}, "event_type", "WildfireSpecialistAgent")
        return {
            "agent": "wildfire_specialist",
            "event_supported": bool_value(payload["event_supported"], "event_supported", "WildfireSpecialistAgent"),
            "event_type": event_type,
            # 面积字段以 LLM 输出为准，但 LLM 的提示词要求严格来自工具。
            # 工具原始输出也完整保存在 tool_results 中，便于报告复核。
            "active_fire_area_km2": float_value(payload["active_fire_area_km2"], "active_fire_area_km2", "WildfireSpecialistAgent"),
            "burned_area_km2": float_value(payload["burned_area_km2"], "burned_area_km2", "WildfireSpecialistAgent"),
            "reason": str(payload["reason"]).strip(),
            "limitations": string_list(payload["limitations"], "limitations", "WildfireSpecialistAgent"),
            "tool_results": tool_results,
        }

    def analyze(self, s2: dict[str, np.ndarray], early_warning: dict[str, Any], sample_id: str) -> dict[str, Any]:
        if not self.llm.configured:
            raise RuntimeError("Wildfire Specialist Agent 需要 DASHSCOPE_API_KEY")
        tool_results = self.tools.run_all(s2)
        result = self.llm.interpret_wildfire_tools(
            sample_id=sample_id,
            early_warning=early_warning,
            tool_outputs=compact_tool_results(tool_results),
        )
        return self.normalize_output(result["json"], tool_results)


class FloodSpecialistAgent:
    """洪水专业智能体。
    职责：
    1. 运行 Sentinel-1 洪水分割工具；
    2. 区分临时淹没区和永久水体；
    3. 输出是否支持洪水及面积估计。
    """

    def __init__(self, tools: FloodTools, llm: EOVisionLanguageClient):
        self.tools = tools
        self.llm = llm

    def normalize_output(self, payload: dict[str, Any], tool_results: dict[str, Any]) -> dict[str, Any]:
        require_fields(
            payload,
            ["event_supported", "event_type", "flood_area_km2", "permanent_water_area_km2", "reason", "limitations"],
            "FloodSpecialistAgent",
        )
        event_type = require_choice(payload["event_type"], {"flood", "no-flood"}, "event_type", "FloodSpecialistAgent")
        return {
            "agent": "flood_specialist",
            "event_supported": bool_value(payload["event_supported"], "event_supported", "FloodSpecialistAgent"),
            "event_type": event_type,
            "flood_area_km2": float_value(payload["flood_area_km2"], "flood_area_km2", "FloodSpecialistAgent"),
            "permanent_water_area_km2": float_value(
                payload["permanent_water_area_km2"],
                "permanent_water_area_km2",
                "FloodSpecialistAgent",
            ),
            "reason": str(payload["reason"]).strip(),
            "limitations": string_list(payload["limitations"], "limitations", "FloodSpecialistAgent"),
            "tool_results": tool_results,
        }

    def analyze(self, s1: dict[str, np.ndarray], early_warning: dict[str, Any], sample_id: str) -> dict[str, Any]:
        if not self.llm.configured:
            raise RuntimeError("Flood Specialist Agent 需要 DASHSCOPE_API_KEY")
        flood_result = self.tools.ml_flood_segmentation(s1)
        tool_results = {"ml_flood": flood_result}
        result = self.llm.interpret_flood_tools(
            sample_id=sample_id,
            early_warning=early_warning,
            tool_outputs=compact_tool_results(tool_results),
        )
        return self.normalize_output(result["json"], tool_results)


class DecisionAgent:
    """汇总决策智能体。

    职责：
    1. 接收 Early Warning 输出和所有已运行 Specialist 输出；
    2. 判断最终事件类型；
    3. 记录冲突，并输出可用于报告展示的最终结论。
    """

    def __init__(self, llm: EOVisionLanguageClient):
        self.llm = llm

    def normalize_output(self, payload: dict[str, Any]) -> dict[str, Any]:
        require_fields(
            payload,
            ["final_event", "alert", "activated_specialists", "supporting_agents", "conflicts", "summary", "recommended_action"],
            "DecisionAgent",
        )
        final_event = require_choice(payload["final_event"], EVENT_TYPES, "final_event", "DecisionAgent")
        action = require_choice(payload["recommended_action"], RECOMMENDED_ACTIONS, "recommended_action", "DecisionAgent")
        return {
            "agent": "decision",
            "final_event": final_event,
            "alert": bool_value(payload["alert"], "alert", "DecisionAgent"),
            "activated_specialists": string_list(payload["activated_specialists"], "activated_specialists", "DecisionAgent"),
            "supporting_agents": string_list(payload["supporting_agents"], "supporting_agents", "DecisionAgent"),
            "conflicts": string_list(payload["conflicts"], "conflicts", "DecisionAgent"),
            "summary": str(payload["summary"]).strip(),
            "recommended_action": action,
        }

    def decide(self, sample_id: str, early_warning: dict[str, Any], selected_specialists: list[str], specialist_reports: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.llm.configured:
            raise RuntimeError("Decision Agent 需要 DASHSCOPE_API_KEY")
        result = self.llm.decide_final(
            sample_id=sample_id,
            early_warning=early_warning,
            selected_specialists=selected_specialists,
            specialist_reports=[specialist_summary(report) for report in specialist_reports],
        )
        return self.normalize_output(result["json"])


class DisasterResponsePipeline:
    """Early Warning -> Specialist -> Decision 的端到端执行器。

    返回结果中保留：
    - `pipeline_trace`：每个节点的 role/input/output；
    - `summary_node`：汇总节点看到的全部输入和最终输出；
    - `final_report`：最适合报告案例展示的最终 JSON。
    """

    def __init__(self, datastore: EODataStore, config: PipelineConfig | None = None):
        self.datastore = datastore
        self.config = config or PipelineConfig()
        self.llm = EOVisionLanguageClient()
        self.early_warning = EarlyWarningAgent(llm=self.llm)
        self.wildfire = WildfireSpecialistAgent(
            WildfireTools(self.config.wildfire_checkpoint, visualization_dir=self.config.visualization_dir),
            llm=self.llm,
        )
        self.flood = FloodSpecialistAgent(
            FloodTools(self.config.flood_checkpoint, visualization_dir=self.config.visualization_dir),
            llm=self.llm,
        )
        self.decision = DecisionAgent(llm=self.llm)

    def select_specialists(self, early_output: dict[str, Any], sample: EOSample) -> list[str]:
        """根据 routed/baseline 模式选择要运行的专业智能体。"""
        if self.config.activate_all_specialists:
            specialists: list[str] = []
            if sample.s2_path is not None:
                specialists.append("wildfire")
            if sample.s1_path is not None:
                specialists.append("flood")
            return specialists
        # routed 模式直接采用 Early Warning Agent 的结构化路由字段；
        # 不再根据 predicted_event 额外写规则，避免两套路由逻辑互相打架。
        return list(early_output["activated_specialists"])

    def run_sample(self, sample: EOSample) -> dict[str, Any]:
        sample_input = sample_input_summary(sample)
        trace: list[dict[str, Any]] = []
        specialists: dict[str, dict[str, Any]] = {}
        specialist_reports: list[dict[str, Any]] = []

        if self.config.visualization_dir:
            sample_vis_dir = Path(self.config.visualization_dir) / sample.sample_id
            self.wildfire.tools.visualization_dir = sample_vis_dir
            self.flood.tools.visualization_dir = sample_vis_dir

        # 1. Early Warning：只看RGB图片，生成候选事件和路由建议。
        early_input = {
            "sample_id": sample.sample_id,
            "rgb_path": sample_input["rgb_path"],
            "available_data": {"sentinel2": bool(sample.s2_path), "sentinel1": bool(sample.s1_path)},
            "output_schema": EARLY_WARNING_SCHEMA,
        }
        early_output = self.early_warning.analyze(sample.rgb_path, sample.sample_id)
        selected_specialists = self.select_specialists(early_output, sample)
        trace.append(
            build_node(
                "early_warning",
                "读取 RGB 快视图，生成灾害候选假设和需要激活的专业智能体。",
                early_input,
                early_output,
            )
        )

        # 2. Specialist：只运行被选中的专家；baseline 模式会强制运行所有可用专家。
        if "wildfire" in selected_specialists:
            if sample.s2_path is None:
                raise FileNotFoundError(f"样本 {sample.sample_id} 被要求运行 wildfire，但缺少 Sentinel-2 数据")
            s2 = self.datastore.load_s2(sample)
            wildfire_input = {
                "sample_id": sample.sample_id,
                "s2_path": sample_input["s2_path"],
                "early_warning_output": early_output,
                "input_bands": ["B8A", "B11", "B12", "B03", "B04"],
                "output_schema": WILDFIRE_SCHEMA,
            }
            wildfire_output = self.wildfire.analyze(s2, early_output, sample.sample_id)
            specialists["wildfire"] = wildfire_output
            specialist_reports.append(wildfire_output)
            trace.append(
                build_node(
                    "wildfire_specialist",
                    "运行 Sentinel-2 野火工具，判断活动火和烧毁区证据。",
                    wildfire_input,
                    wildfire_output,
                )
            )

        if "flood" in selected_specialists:
            if sample.s1_path is None:
                raise FileNotFoundError(f"样本 {sample.sample_id} 被要求运行 flood，但缺少 Sentinel-1 数据")
            s1 = self.datastore.load_s1(sample)
            flood_input = {
                "sample_id": sample.sample_id,
                "s1_path": sample_input["s1_path"],
                "early_warning_output": early_output,
                "input_bands": ["VV", "VH", "VV/VH"],
                "output_schema": FLOOD_SCHEMA,
            }
            flood_output = self.flood.analyze(s1, early_output, sample.sample_id)
            specialists["flood"] = flood_output
            specialist_reports.append(flood_output)
            trace.append(
                build_node(
                    "flood_specialist",
                    "运行 Sentinel-1 洪水分割工具，区分临时淹没区和永久水体。",
                    flood_input,
                    flood_output,
                )
            )

        # 3. Decision：汇总节点必须看到所有上游输入和输出，方便报告展示。
        decision_input = {
            "sample": sample_input,
            "routing_mode": "baseline_all_specialists" if self.config.activate_all_specialists else "early_warning_routed",
            "selected_specialists": selected_specialists,
            "upstream_nodes": trace,
            "output_schema": DECISION_SCHEMA,
        }
        decision_output = self.decision.decide(sample.sample_id, early_output, selected_specialists, specialist_reports)
        decision_node = build_node(
            "decision",
            "融合 Early Warning 和 Specialist 报告，输出最终事件、告警和处置建议。",
            decision_input,
            decision_output,
        )
        trace.append(decision_node)

        return {
            "sample_id": sample.sample_id,
            "label": sample.label,
            "routing_mode": decision_input["routing_mode"],
            "selected_specialists": selected_specialists,
            "sample_input": sample_input,
            "early_warning": early_output,
            "specialists": specialists,
            "decision": decision_output,
            "summary_node": decision_node,
            "pipeline_trace": trace,
            "final_report": decision_output,
        }
