# -*- coding: utf-8 -*-
import logging
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
from utils.exceptions import AnalysisError
logger = logging.getLogger(__name__)

class Analyzer:
    """统计分析引擎：描述统计、分组聚合、趋势、相关性、分布、占比"""

    def __init__(self):
        self.df: Optional[pd.DataFrame] = None

    def set_data(self, df: pd.DataFrame):
        self.df = df

    def describe_numeric(self, cols: List[str]) -> Optional[pd.DataFrame]:
        if not cols: return None
        valid = [c for c in cols if c in self.df.columns]
        if not valid: return None
        return self.df[valid].describe(percentiles=[0.25, 0.5, 0.75]).T

    def describe_category(self, cols: List[str], top_n: int = 5) -> List[Dict[str, Any]]:
        if not cols: return []
        rows: List[Dict[str, Any]] = []
        for c in cols:
            if c not in self.df.columns: continue
            vc = self.df[c].value_counts().head(top_n)
            top_str = ", ".join([f"{k}({v})" for k, v in vc.items()])
            rows.append({"字段": c, "唯一值数": self.df[c].nunique(), "Top值": top_str})
        return rows

    def group_aggregate(self, group_col: str, value_col: str,
                        agg_func: str = "sum", top_n: int = 10) -> pd.Series:
        if group_col not in self.df.columns or value_col not in self.df.columns:
            raise AnalysisError(f"字段不存在: {group_col} 或 {value_col}")
        result = self.df.groupby(group_col)[value_col].agg(agg_func).sort_values(ascending=False)
        return result.head(top_n)

    def trend_analysis(self, time_col: str, value_col: str) -> Dict[str, Any]:
        if time_col not in self.df.columns or value_col not in self.df.columns:
            raise AnalysisError(f"字段不存在: {time_col} 或 {value_col}")
        df_t = self.df.set_index(time_col).sort_index()
        monthly = df_t[value_col].resample("ME").sum()
        result: Dict[str, Any] = {"月度汇总": monthly}
        if len(monthly) >= 13:
            yoy = monthly.pct_change(12).dropna() * 100
            result["月度同比_pct"] = yoy
        return result

    def correlation_matrix(self, cols: List[str]) -> Optional[pd.DataFrame]:
        valid = [c for c in cols if c in self.df.columns]
        if len(valid) < 2: return None
        return self.df[valid].corr()

    def distribution(self, value_col: str) -> Dict[str, Any]:
        if value_col not in self.df.columns:
            raise AnalysisError(f"字段不存在: {value_col}")
        s = self.df[value_col].dropna()
        return {"均值": s.mean(), "中位数": s.median(), "标准差": s.std(),
                "最小值": s.min(), "最大值": s.max(),
                "偏度": float(s.skew()), "峰度": float(s.kurtosis())}

    def proportion(self, cat_col: str, top_n: int = 5) -> Optional[pd.Series]:
        if cat_col not in self.df.columns: return None
        return (self.df[cat_col].value_counts(normalize=True) * 100).head(top_n)
