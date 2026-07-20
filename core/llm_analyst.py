# -*- coding: utf-8 -*-
"""LLM 驱动的智能分析引擎 —— 让模型直接看数据、写代码、生成洞察"""
import os, re, logging, io, traceback
from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from utils.config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    REQUEST_TIMEOUT, OUTPUT_DIR, DEFAULT_DPI
)
logger = logging.getLogger(__name__)

CODE_GENERATION_PROMPT = """你是资深数据分析师。以下是用户上传的数据集信息，请根据用户问题生成 Python 分析代码。

## 数据集信息
{schema}

## 数据样本（前10行）
{sample}

## 用户问题
{question}

## 要求
请生成一段 Python 代码来完成这个分析。代码运行环境中已提供以下对象：
- `df`: 完整的 pandas DataFrame（已加载，包括所有行）
- `pd`: pandas 模块
- `np`: numpy 模块
- `plt`: matplotlib.pyplot（Agg 后端，可直接绘图）
- `sns`: seaborn 模块

代码必须：
1. 将所有关键分析结果保存到 dict 变量 `findings` 中（必须定义）
2. `findings` 的每个 key 用中文描述，value 可以是数字、字符串、列表或可 JSON 序列化的对象
3. 如需绘图，使用 plt.figure() 创建新图，不要调用 plt.show()
4. 将图表摘要信息存入 `findings["图表"]` 字段（描述你画了什么图）
5. 代码中不要包含任何文件读写操作
6. 不要使用 input() 或任何需要用户交互的函数
7. 直接返回 Python 代码，不要用 ```python``` 包裹，不要添加解释文字
"""

INSIGHT_PROMPT = """你是资深商业数据分析师。基于以下分析结果，用中文撰写数据驱动的业务洞察。

## 用户原始问题
{question}

## 分析结果
{findings_summary}

## 要求
请撰写 3-5 条具体的、有数据支撑的业务洞察与建议：
1. 每条洞察必须引用分析结果中的具体数字或发现
2. 避免泛泛而谈（如"建议关注数据质量"）
3. 指出数据中值得注意的模式、异常或趋势
4. 如有必要，给出可操作的后续分析建议
5. 用自然段落形式输出，不要用列表编号
"""


class LLMAnalyst:
    """LLM 驱动的智能分析引擎

    工作流程：
    1. 根据数据 schema + 样本 + 用户问题 → LLM 生成分析代码
    2. 在沙箱中执行代码，捕获结果和图表
    3. 将分析结果发给 LLM → 生成业务洞察
    """

    def __init__(self):
        self.last_code: str = ""
        self.last_findings: Dict[str, Any] = {}
        self.last_insights: str = ""
        self.figures: List[str] = []

    def analyze(self, question: str, df: pd.DataFrame,
                numeric_cols: List[str], category_cols: List[str],
                datetime_cols: List[str],
                data_profile: Dict[str, Any]) -> Dict[str, Any]:
        """执行完整的智能分析流程"""
        if not DEEPSEEK_API_KEY:
            return {"error": "需要配置 DEEPSEEK_API_KEY 环境变量才能使用智能分析模式",
                    "insights": "", "code": "", "findings": {}, "figures": []}

        self.figures = []

        # Step 1: 构建数据上下文
        schema_text = self._build_schema(df, numeric_cols, category_cols, datetime_cols, data_profile)
        sample_text = self._build_sample(df)

        # Step 2: LLM 生成分析代码
        code = self._call_llm(
            CODE_GENERATION_PROMPT.format(schema=schema_text, sample=sample_text, question=question),
            temperature=0.2, max_tokens=2000
        )
        self.last_code = code
        logger.info(f"LLM 生成代码 ({len(code)} 字符)")

        # Step 3: 沙箱执行代码
        findings, figures = self._execute_sandbox(code, df)
        self.last_findings = findings
        self.figures = figures
        logger.info(f"沙箱执行完成: findings={list(findings.keys())}, figures={len(figures)}")

        # Step 4: LLM 生成洞察
        insights = ""
        if findings and len(findings) > 1:
            findings_summary = self._format_findings(findings)
            insights = self._call_llm(
                INSIGHT_PROMPT.format(question=question, findings_summary=findings_summary),
                temperature=0.6, max_tokens=1200
            )
        self.last_insights = insights

        return {
            "code": code,
            "findings": findings,
            "insights": insights,
            "figures": figures,
        }

    # ── 内部方法 ──

    def _build_schema(self, df: pd.DataFrame, nums: List[str], cats: List[str],
                      dts: List[str], profile: Dict[str, Any]) -> str:
        lines = [
            f"- 文件名: {profile.get('file_name', 'unknown')}",
            f"- 行数: {profile.get('rows', 0):,}, 列数: {profile.get('cols', 0)}",
            f"- 内存: {profile.get('memory_mb', 0):.1f} MB",
        ]
        if nums: lines.append(f"- 数值字段: {nums}")
        if cats: lines.append(f"- 分类字段: {cats}")
        if dts: lines.append(f"- 时间字段: {dts}")
        lines.append(f"- 全部字段: {list(df.columns)}")
        for col in df.columns:
            dtype = df[col].dtype
            nulls = df[col].isna().sum()
            uniq = df[col].nunique()
            lines.append(f"  {col}: dtype={dtype}, 缺失={nulls}, 唯一值={uniq}")
        return "\n".join(lines)

    def _build_sample(self, df: pd.DataFrame) -> str:
        sample = df.head(10)
        return sample.to_string(max_rows=10, max_cols=20)

    def _format_findings(self, findings: Dict[str, Any]) -> str:
        lines = []
        for k, v in findings.items():
            if isinstance(v, pd.DataFrame):
                lines.append(f"{k}:\n{v.to_string(max_rows=10)}")
            elif isinstance(v, pd.Series):
                lines.append(f"{k}:\n{v.to_string()}")
            elif isinstance(v, (list, dict)):
                lines.append(f"{k}: {v}")
            elif isinstance(v, float):
                lines.append(f"{k}: {v:,.4f}")
            else:
                lines.append(f"{k}: {v}")
        return "\n".join(lines)

    def _call_llm(self, prompt: str, temperature: float = 0.2,
                  max_tokens: int = 2000) -> str:
        import requests
        resp = requests.post(
            f"{DEEPSEEK_BASE_URL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                     "Content-Type": "application/json"},
            json={"model": DEEPSEEK_MODEL,
                  "messages": [{"role": "user", "content": prompt}],
                  "temperature": temperature, "max_tokens": max_tokens},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        content = content.strip()
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)
        return content

    def _execute_sandbox(self, code: str, df: pd.DataFrame) -> tuple:
        """在受限命名空间中执行 LLM 生成的代码"""
        namespace: Dict[str, Any] = {
            "pd": pd, "np": np, "plt": plt, "sns": sns,
            "df": df.copy(),
        }

        figures: List[str] = []
        findings: Dict[str, Any] = {}

        old_figures = plt.get_fignums()

        try:
            exec(code, {"__builtins__": __builtins__}, namespace)
        except Exception as e:
            logger.error(f"代码执行失败: {e}\n{traceback.format_exc()}")
            findings["执行错误"] = str(e)
            findings["错误详情"] = traceback.format_exc()
            return findings, figures

        findings = namespace.get("findings", {})

        new_figs = [n for n in plt.get_fignums() if n not in old_figures]
        for i, fignum in enumerate(new_figs):
            fig = plt.figure(fignum)
            suffix = f"llm_chart_{i+1}"
            name = re.sub(r'[\\/*?:"<>|]', "_", suffix)
            fp = os.path.join(OUTPUT_DIR, f"{name}.png").replace(" ", "_")
            fig.savefig(fp, dpi=DEFAULT_DPI, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            figures.append(fp)
            logger.info(f"LLM 图表保存: {fp}")

        return findings, figures

    def reset(self):
        self.last_code = ""
        self.last_findings = {}
        self.last_insights = ""
        self.figures = []
