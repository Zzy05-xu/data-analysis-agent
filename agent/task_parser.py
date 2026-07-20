# -*- coding: utf-8 -*-
import json, logging, os, hashlib
from typing import List, Dict, Any, Optional
from utils.config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, REQUEST_TIMEOUT
from utils.exceptions import ParseError
logger = logging.getLogger(__name__)

class TaskParser:
    """自然语言需求解析器 - DeepSeek API + 规则兜底 + LRU 缓存"""

    KEYWORDS: Dict[str, List[str]] = {
        "load": ["加载", "读取", "导入", "上传", "打开"],
        "clean": ["清洗", "去重", "缺失", "异常", "填充", "空值"],
        "describe": ["描述", "统计", "汇总", "概况", "概览", "画像", "总结"],
        "group": ["分组", "按", "每个", "各个", "不同", "分类", "对比"],
        "trend": ["趋势", "变化", "走势", "时间", "同比", "环比", "增长"],
        "correlation": ["相关", "关联", "关系", "影响"],
        "distribution": ["分布", "直方图", "箱线", "范围", "区间"],
        "proportion": ["占比", "比例", "构成", "比重", "饼图", "份额"],
        "top_n": ["排名", "前", "top", "最高", "最低", "最大", "最小"],
        "visualize": ["画", "图", "图表", "可视化", "展示", "绘制"],
        "export": ["导出", "保存", "输出", "下载"],
    }

    _cache: Dict[str, List[Dict[str, Any]]] = {}
    _cache_max_size: int = 64

    @classmethod
    def _cache_key(cls, text: str, nums: List[str], cats: List[str],
                   dts: List[str]) -> str:
        raw = f"{text}|{','.join(sorted(nums))}|{','.join(sorted(cats))}|{','.join(sorted(dts))}"
        return hashlib.md5(raw.encode()).hexdigest()

    @classmethod
    def _cache_get(cls, key: str) -> Optional[List[Dict[str, Any]]]:
        return cls._cache.get(key)

    @classmethod
    def _cache_set(cls, key: str, value: List[Dict[str, Any]]):
        if len(cls._cache) >= cls._cache_max_size:
            oldest = next(iter(cls._cache))
            del cls._cache[oldest]
        cls._cache[key] = value

    def parse(self, user_input: str, numeric_cols: Optional[List[str]] = None,
              category_cols: Optional[List[str]] = None,
              datetime_cols: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        numeric_cols = numeric_cols or []
        category_cols = category_cols or []
        datetime_cols = datetime_cols or []
        text = user_input.strip()
        if not text:
            return self._default_steps()

        cache_key = self._cache_key(text, numeric_cols, category_cols, datetime_cols)
        cached = self._cache_get(cache_key)
        if cached is not None:
            logger.info(f"LLM 缓存命中: {text[:30]}...")
            return cached

        if DEEPSEEK_API_KEY:
            try:
                steps = self._llm_parse(text, numeric_cols, category_cols, datetime_cols)
                self._cache_set(cache_key, steps)
                return steps
            except Exception as e:
                logger.warning(f"LLM解析失败，降级规则模式: {e}")
        steps = self._rule_parse(text, numeric_cols, category_cols, datetime_cols)
        self._cache_set(cache_key, steps)
        return steps

    def _llm_parse(self, text: str, nums: List[str], cats: List[str],
                   dts: List[str]) -> List[Dict[str, Any]]:
        import requests
        prompt = self._build_prompt(text, nums, cats, dts)
        resp = requests.post(
            f"{DEEPSEEK_BASE_URL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                     "Content-Type": "application/json"},
            json={"model": DEEPSEEK_MODEL,
                  "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0.1, "max_tokens": 800},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("\n```", 1)[0]
        steps = json.loads(content)
        logger.info(f"LLM解析结果: {steps}")
        return steps if isinstance(steps, list) else [steps]

    def _build_prompt(self, text: str, nums: List[str], cats: List[str],
                      dts: List[str]) -> str:
        lines = [
            "你是数据分析任务规划专家。用户上传了一个数据集，以下是字段信息：",
            f"数值字段: {nums if nums else '无'}",
            f"分类字段: {cats if cats else '无'}",
            f"时间字段: {dts if dts else '无'}",
            "",
            f'用户需求: "{text}"',
            "",
            "请将用户需求拆解为有序执行步骤，以JSON数组返回。每步包含：",
            '- "action": 操作类型 (load/clean/describe/group_aggregate/trend/correlation/distribution/proportion/top_n/visualize/export)',
            '- "params": 参数字典',
            '- "reason": 简短原因说明',
            "",
            "可用操作:",
            '- load: 加载数据',
            '- clean: 清洗数据',
            '- describe: 描述性统计, params: {}',
            '- group_aggregate: 分组聚合, params: {"group_col":"字段名","value_col":"字段名","agg":"sum/mean/count","top_n":10}',
            '- trend: 趋势分析, params: {"time_col":"字段名","value_col":"字段名"}',
            '- correlation: 相关性分析, params: {}',
            '- distribution: 分布分析, params: {"value_col":"字段名"}',
            '- proportion: 占比分析, params: {"cat_col":"字段名"}',
            '- top_n: TopN排名, params: {"group_col":"字段名","value_col":"字段名","n":10}',
            '- visualize: 可视化, params: {"chart_type":"trend/bar/pie/dist/heatmap","time_col":"字段名或null","value_col":"字段名或null","group_col":"字段名或null"}',
            '- export: 导出结果, params: {}',
            "",
            "重要规则:",
            "1. 字段名必须从上述列表中选择",
            "2. 用户要求画图/展示时，在分析步骤后添加 visualize",
            "3. 用户要求导出/保存时，在最后添加 export",
            "4. 只返回JSON数组，不要其他文字",
        ]
        return "\n".join(lines)

    def _rule_parse(self, text: str, nums: List[str], cats: List[str],
                    dts: List[str]) -> List[Dict[str, Any]]:
        steps: List[Dict[str, Any]] = [
            {"action": "load", "params": {}, "reason": "加载数据"},
            {"action": "clean", "params": {}, "reason": "清洗数据"},
        ]
        low = text.lower()
        if any(kw in low for kw in ["描述", "统计", "汇总", "概况", "概览", "画像"]):
            steps.append({"action": "describe", "params": {}, "reason": "描述性统计"})
        for kw in ["趋势", "变化", "走势"]:
            if kw in low and dts and nums:
                steps.append({"action": "trend", "params": {"time_col": dts[0], "value_col": nums[0]},
                              "reason": f"趋势分析: {nums[0]} 随 {dts[0]} 变化"})
                break
        for kw in ["相关", "关联", "关系"]:
            if kw in low and len(nums) >= 2:
                steps.append({"action": "correlation", "params": {}, "reason": "相关性分析"})
                break
        for kw in ["对比", "分组", "按", "每个", "各个", "不同", "分类"]:
            if kw in low and cats and nums:
                gc = self._find_col(low, cats)
                vc = self._find_col(low, nums)
                if gc and vc:
                    steps.append({"action": "group_aggregate",
                                  "params": {"group_col": gc, "value_col": vc,
                                             "agg": "sum", "top_n": 10},
                                  "reason": f"按{gc}分组聚合{vc}"})
                    break
        for kw in ["占比", "比例", "构成", "比重", "份额"]:
            if kw in low and cats:
                cc = self._find_col(low, cats)
                if cc:
                    steps.append({"action": "proportion",
                                  "params": {"cat_col": cc},
                                  "reason": f"{cc}占比分析"})
                    break
        if any(kw in low for kw in ["画", "图", "图表", "可视化", "展示", "绘制"]):
            steps.append({"action": "visualize",
                          "params": {"chart_type": "auto",
                                     "time_col": dts[0] if dts else None,
                                     "value_col": nums[0] if nums else None,
                                     "group_col": cats[0] if cats else None},
                          "reason": "生成可视化图表"})
        if any(kw in low for kw in ["导出", "保存", "输出", "下载"]):
            steps.append({"action": "export", "params": {}, "reason": "导出结果"})
        if len(steps) <= 2:
            steps.append({"action": "describe", "params": {}, "reason": "默认描述性统计"})
        logger.info(f"规则解析结果: {steps}")
        return steps

    @staticmethod
    def _find_col(text: str, candidates: List[str]) -> Optional[str]:
        for c in candidates:
            if c.lower() in text.lower():
                return c
        return candidates[0] if candidates else None

    @staticmethod
    def _default_steps() -> List[Dict[str, Any]]:
        return [
            {"action": "load", "params": {}, "reason": "加载数据"},
            {"action": "clean", "params": {}, "reason": "清洗数据"},
            {"action": "describe", "params": {}, "reason": "描述性统计"},
            {"action": "visualize", "params": {"chart_type": "auto"}, "reason": "可视化"},
        ]
