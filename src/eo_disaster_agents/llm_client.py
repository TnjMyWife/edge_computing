from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any


DASHSCOPE_BASE_URL = "http://localhost:8000/v1"
EARLY_WARNING_MODEL = "local-qwen2-vl-2B-int4"
SPECIALIST_MODEL = "local-qwen2.5-ins-3B-int8"
DECISION_MODEL = "local-qwen2.5-ins-3B-int8"


def read_image_base64(path: str | Path) -> str:
    """读取本地图像并转为 data URL 所需的 base64 字符串。"""
    return base64.b64encode(Path(path).read_bytes()).decode("utf-8")


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型回复中提取 JSON 对象。

    提示词要求模型只返回 JSON，但真实 API 偶尔会包一层 markdown。
    这里仅做 JSON 提取，不补字段、不改含义；字段校验交给 agents.py。
    """
    stripped = (text or "").strip()
    candidates = [stripped]
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        candidates.append(stripped[start : end + 1])

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ValueError(f"模型没有返回可解析 JSON：{text[:300]}")


class EOVisionLanguageClient:
    """Qwen API 客户端。

    本项目不在 agent 层做规则兜底。只要 API key、模型或 JSON 输出不可用，
    程序会直接报错，便于作业展示时定位问题。
    """

    def __init__(self, max_tokens: int = 1200):
        self.api_key = "qwen"
        self.base_url = DASHSCOPE_BASE_URL
        self.max_tokens = max_tokens
        self.client = None

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def openai_client(self):
        """延迟创建 OpenAI-compatible 客户端。"""
        if not self.api_key:
            raise RuntimeError("未配置 DASHSCOPE_API_KEY")
        if self.client is not None:
            return self.client
        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise RuntimeError("缺少 openai SDK。请先安装 requirements.txt") from exc
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self.client

    def chat_json(
        self,
        *,
        model: str,
        system_prompt: str,
        user_content: str | list[dict[str, Any]],
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """调用模型并返回解析后的 JSON。

        返回值只保留 `model` 和 `json`，避免把接口原始回复写进最终结果。
        """
        client = self.openai_client()
        kwargs = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_tokens or self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if model.startswith(("qwen3.5", "qwen3.6", "qwen3.7", "qwen3-vl")):
            kwargs["extra_body"] = {"enable_thinking": False}
        response = client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content or ""
        return {"model": model, "json": extract_json_object(content)}

    def classify_rgb_scene(self, rgb_path: str | Path, sample_id: str = "") -> dict[str, Any]:
        """Early Warning Agent：只看 RGB 快视图，生成路由假设。"""
        image_b64 = read_image_base64(rgb_path)
        system_prompt = (
            "你是星载灾害预警多智能体系统中的 Early Warning Agent。\n"
            "整个链路包含三个阶段：\n"
            "1. Early Warning Agent：读取 RGB 快视图，生成候选灾害假设和专家路由建议。\n"
            "2. Specialist Agent：被触发后读取 Sentinel-2 或 Sentinel-1 数据，运行专业遥感工具并输出面积估计。\n"
            "3. Decision Agent：融合早期假设和专业报告，生成最终告警。\n"
            "你的职责只在第 1 阶段：快速筛查，不做面积估计，不替代专业工具。\n"
            "必须只输出一个 JSON 对象，不要 markdown，不要额外文字。"
        )
        user_prompt = (
            f"样本 ID：{sample_id or 'unknown'}\n\n"
            "请根据 RGB 图像判断候选事件，并填写以下字段：\n"
            "- predicted_event：只能是 wildfire、flood、no-disaster。\n"
            "- activated_specialists：建议激活的专家列表，只能包含 wildfire 和 flood；无灾害时为空数组。\n"
            "- reason：用中文解释 RGB 图像中的依据。\n"
            "- visual_cues：最多 3 个关键词或短语。\n\n"
            "判断参考：\n"
            "- wildfire：烟羽、明火、火线、烧毁迹地、植被异常。\n"
            "- flood：大范围异常水体、河流泛滥、城市/农田被水体包围、低洼区积水。\n"
            "- no-disaster：缺少明确灾害线索。\n\n"
            "输出 JSON 模板：\n"
            "{\n"
            '  "predicted_event": "wildfire|flood|no-disaster",\n'
            '  "activated_specialists": ["wildfire"] 或 ["flood"] 或 ["wildfire", "flood"] 或 [],\n'
            '  "reason": "中文解释",\n'
            '  "visual_cues": ["线索1", "线索2"]\n'
            "}"
        )
        return self.chat_json(
            model=EARLY_WARNING_MODEL,
            system_prompt=system_prompt,
            user_content=[
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ],
        )

    def interpret_wildfire_tools(
        self,
        *,
        sample_id: str,
        early_warning: dict[str, Any],
        tool_outputs: dict[str, Any],
    ) -> dict[str, Any]:
        """Wildfire Specialist Agent：解释 Sentinel-2 野火工具输出。"""
        system_prompt = (
            "你是星载灾害预警多智能体系统中的 Wildfire Specialist Agent。\n"
            "链路职责说明：\n"
            "- Early Warning Agent 已经根据 RGB 图像给出候选灾害假设。\n"
            "- 你负责第 2 阶段：只解释 Sentinel-2 野火工具输出，判断是否支持活动野火。\n"
            "- Decision Agent 会读取你的 JSON，与其他智能体报告一起生成最终告警。\n"
            "你不能编造工具没有给出的检测结果；面积必须来自工具字段。\n"
            "必须只输出一个 JSON 对象，不要 markdown，不要额外文字。"
        )
        user_prompt = (
            f"样本 ID：{sample_id or 'unknown'}\n\n"
            "上游 Early Warning 输出如下：\n"
            f"{json.dumps(early_warning, ensure_ascii=False)}\n\n"
            "野火工具输出如下：\n"
            f"{json.dumps(tool_outputs, ensure_ascii=False)}\n\n"
            "工具字段含义：\n"
            "1. ml_active_fire：活动火分割工具。tool_mode=deeplabv3_checkpoint 表示 DeepLabV3 模型输出；"
            "tool_mode=spectral_fallback_no_checkpoint 表示无 checkpoint 时的 SWIR/NHI 阈值兜底。"
            "decision=fire 或 fire_detected=true 表示检测到活动火；"
            "active_fire_area_km2/area_km2 是活动火面积。\n"
            "2. index_active_fire：NHI 指数活动火工具。nhi_swir_max 和 nhi_swnir_max 表示 SWIR/NIR 热异常强度；"
            "water_mask_fraction 表示 MNDWI 水体掩膜比例；thresholds 是阈值配置。\n"
            "3. burned_area：BAI/SWIR 辅助工具。burned_area_detected 表示检测到烧毁或高温残留候选区；"
            "它只能作为辅助证据，不能单独证明活动火。\n\n"
            "请输出 JSON，字段含义如下：\n"
            "- event_supported：true 表示工具证据支持活动野火；false 表示不支持。\n"
            "- event_type：wildfire 或 no-wildfire。\n"
            "- active_fire_area_km2：活动火面积，单位平方公里。\n"
            "- burned_area_km2：烧毁/热残留候选面积，单位平方公里。\n"
            "- reason：中文解释 ML/兜底工具、NHI、BAI 证据如何支持或否定野火；如果 tool_mode 是 fallback，需要说明证据可靠性较弱。\n"
            "- limitations：证据局限性数组，可为空。\n\n"
            "输出 JSON 模板：\n"
            "{\n"
            '  "event_supported": true,\n'
            '  "event_type": "wildfire|no-wildfire",\n'
            '  "active_fire_area_km2": 0.0,\n'
            '  "burned_area_km2": 0.0,\n'
            '  "reason": "中文解释",\n'
            '  "limitations": []\n'
            "}"
        )
        return self.chat_json(
            model=SPECIALIST_MODEL,
            system_prompt=system_prompt,
            user_content=user_prompt,
        )

    def interpret_flood_tools(
        self,
        *,
        sample_id: str,
        early_warning: dict[str, Any],
        tool_outputs: dict[str, Any],
    ) -> dict[str, Any]:
        """Flood Specialist Agent：解释 Sentinel-1 洪水工具输出。"""
        system_prompt = (
            "你是星载灾害预警多智能体系统中的 Flood Specialist Agent。\n"
            "链路职责说明：\n"
            "- Early Warning Agent 已经根据 RGB 图像给出候选灾害假设。\n"
            "- 你负责第 2 阶段：只解释 Sentinel-1 SAR 洪水分割工具输出。\n"
            "- Decision Agent 会读取你的 JSON，与其他智能体报告一起生成最终告警。\n"
            "你必须区分临时淹没区和永久水体；永久水体不是洪水证据。\n"
            "必须只输出一个 JSON 对象，不要 markdown，不要额外文字。"
        )
        user_prompt = (
            f"样本 ID：{sample_id or 'unknown'}\n\n"
            "上游 Early Warning 输出如下：\n"
            f"{json.dumps(early_warning, ensure_ascii=False)}\n\n"
            "洪水工具输出如下：\n"
            f"{json.dumps(tool_outputs, ensure_ascii=False)}\n\n"
            "工具字段含义：\n"
            "1. ml_flood：Sentinel-1 SAR 洪水分割工具，输入 VV、VH、VV/VH。"
            "tool_mode=deeplabv3_checkpoint 表示 DeepLabV3 三分类模型输出；"
            "tool_mode=sar_threshold_fallback_no_checkpoint 表示无 checkpoint 时的 SAR 暗水体阈值兜底。\n"
            "2. 训练标签三类：0=干地/其他，1=临时淹没区，2=永久水体。\n"
            "3. 后处理只把类别 1 作为洪水；类别 2 永久水体必须归为非洪水。\n"
            "4. flood_area_km2/area_km2 是临时淹没区面积；permanent_water_area_km2 是永久水体面积。\n"
            "5. coverage_fraction 是临时淹没区覆盖比例；decision_coverage_threshold 是洪水判定阈值。\n\n"
            "请输出 JSON，字段含义如下：\n"
            "- event_supported：true 表示工具证据支持洪水；false 表示不支持。\n"
            "- event_type：flood 或 no-flood。\n"
            "- flood_area_km2：临时淹没区面积，单位平方公里。\n"
            "- permanent_water_area_km2：永久水体面积，单位平方公里，不计入洪水。\n"
            "- reason：中文解释 SAR 证据如何支持或否定洪水；如果 tool_mode 是 fallback，需要说明永久水体区分能力有限。\n"
            "- limitations：证据局限性数组，可为空。\n\n"
            "输出 JSON 模板：\n"
            "{\n"
            '  "event_supported": true,\n'
            '  "event_type": "flood|no-flood",\n'
            '  "flood_area_km2": 0.0,\n'
            '  "permanent_water_area_km2": 0.0,\n'
            '  "reason": "中文解释",\n'
            '  "limitations": []\n'
            "}"
        )
        return self.chat_json(
            model=SPECIALIST_MODEL,
            system_prompt=system_prompt,
            user_content=user_prompt,
        )

    def decide_final(
        self,
        *,
        sample_id: str,
        early_warning: dict[str, Any],
        selected_specialists: list[str],
        specialist_reports: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Decision Agent：融合所有上游 JSON，输出最终告警。"""
        system_prompt = (
            "你是星载灾害预警多智能体系统中的 Decision Agent。\n"
            "链路职责说明：\n"
            "- Early Warning Agent 给出初始 RGB 灾害假设和建议路由。\n"
            "- Specialist Agent 使用专业遥感工具验证候选灾害，并输出面积估计。\n"
            "- 你负责第 3 阶段：融合所有上游 JSON，解决冲突，生成最终告警。\n"
            "专业工具证据优先于 RGB 初始假设；如果没有专业证据支持，不能仅凭早期假设触发高等级告警。\n"
            "必须只输出一个 JSON 对象，不要 markdown，不要额外文字。"
        )
        user_prompt = (
            f"样本 ID：{sample_id or 'unknown'}\n\n"
            "Early Warning 输出：\n"
            f"{json.dumps(early_warning, ensure_ascii=False)}\n\n"
            "本次实际运行的专业智能体：\n"
            f"{json.dumps(selected_specialists, ensure_ascii=False)}\n\n"
            "Specialist 报告列表：\n"
            f"{json.dumps(specialist_reports, ensure_ascii=False)}\n\n"
            "请输出 JSON，字段含义如下：\n"
            "- final_event：wildfire、flood、multi-hazard 或 no-disaster。\n"
            "- alert：是否触发告警。\n"
            "- activated_specialists：本次实际运行的专业智能体列表。\n"
            "- supporting_agents：最终结论依赖的智能体名称。\n"
            "- conflicts：早期预警与专业证据之间的冲突说明，可为空数组。\n"
            "- summary：中文最终报告，包含关键面积或证据。\n"
            "- recommended_action：none、monitor、downlink_priority 或 emergency_alert。\n\n"
            "输出 JSON 模板：\n"
            "{\n"
            '  "final_event": "wildfire|flood|multi-hazard|no-disaster",\n'
            '  "alert": true,\n'
            '  "activated_specialists": ["wildfire"],\n'
            '  "supporting_agents": ["early_warning", "wildfire_specialist"],\n'
            '  "conflicts": [],\n'
            '  "summary": "中文最终报告",\n'
            '  "recommended_action": "none|monitor|downlink_priority|emergency_alert"\n'
            "}"
        )
        return self.chat_json(
            model=DECISION_MODEL,
            system_prompt=system_prompt,
            user_content=user_prompt,
        )
