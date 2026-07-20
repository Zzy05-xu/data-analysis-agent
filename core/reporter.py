# -*- coding: utf-8 -*-
import os
from datetime import datetime
from typing import List, Dict, Any, Optional

class Reporter:
    """分析报告生成器：支持 LLM 动态洞察"""

    def __init__(self, topic: str = "数据分析报告"):
        self.topic = topic

    def generate(self, data_profile: Dict[str, Any],
                 clean_summary: List[str],
                 analysis_results: Dict[str, Any],
                 saved_files: Optional[List[str]] = None,
                 llm_insights: str = "") -> str:
        lines: List[str] = []
        lines.append("=" * 60)
        lines.append(f"  {self.topic} - 分析报告")
        lines.append(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 60)
        if data_profile:
            p = data_profile
            lines.append("\n[数据质量评价]")
            lines.append(f"  文件: {p.get('file_name','')}")
            lines.append(f"  行数: {p.get('rows',0):,}  列数: {p.get('cols',0)}")
            lines.append(f"  内存占用: {p.get('memory_mb',0):.2f} MB")
            dups = p.get('duplicates', 0)
            if dups > 0: lines.append(f"  原始重复行: {dups:,}")
        if clean_summary:
            for line in clean_summary:
                lines.append(f"  {line}")
        if analysis_results:
            lines.append("\n[核心指标]")
            for k, v in analysis_results.items():
                if k == "smart_analysis":
                    findings = v.get("findings", {})
                    for fk, fv in findings.items():
                        if isinstance(fv, float):
                            lines.append(f"  {fk}: {fv:,.4f}")
                        else:
                            lines.append(f"  {fk}: {fv}")
                elif isinstance(v, dict):
                    lines.append(f"  {k}:")
                    for sk, sv in v.items():
                        if isinstance(sv, float):
                            lines.append(f"    {sk}: {sv:,.2f}")
                        else:
                            lines.append(f"    {sk}: {sv}")
        if llm_insights:
            lines.append("\n[LLM 分析洞察]")
            for line in llm_insights.strip().split("\n"):
                lines.append(f"  {line}")
        else:
            lines.append("\n[业务洞察与建议]")
            lines.append("  1. 关注缺失值与异常值集中的字段，排查数据采集环节问题")
            lines.append("  2. 数值分布偏态明显时考虑数据变换（标准化/对数化）")
            lines.append("  3. 高度相关的字段对可考虑降维以简化后续建模")
        if saved_files:
            lines.append("\n[输出文件]")
            for fp in saved_files:
                lines.append(f"  {fp}")
        lines.append(f"\n{'='*60}")
        return "\n".join(lines)

    def save(self, text: str, output_dir: str) -> str:
        fp = os.path.join(output_dir, "分析报告.txt")
        with open(fp, "w", encoding="utf-8") as f:
            f.write(text)
        return fp
