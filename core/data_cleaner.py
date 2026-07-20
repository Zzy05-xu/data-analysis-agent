# -*- coding: utf-8 -*-
import logging
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
from utils.config import NUMERIC_FILL_STRATEGY, CATEGORICAL_FILL_STRATEGY, OUTLIER_SIGMA, OUTLIER_METHOD, IQR_MULTIPLIER
from utils.exceptions import DataCleanError
logger = logging.getLogger(__name__)

class DataCleaner:
    """智能数据清洗器：去重 + 缺失填充 + 异常检测（3σ / IQR 可选）"""

    def __init__(self):
        self.report: Dict[str, Any] = {}

    def clean(self, df: pd.DataFrame, numeric_cols: Optional[List[str]] = None,
              category_cols: Optional[List[str]] = None,
              datetime_cols: Optional[List[str]] = None) -> pd.DataFrame:
        if df is None:
            raise DataCleanError("数据为空，无法清洗")
        numeric_cols = numeric_cols or []
        category_cols = category_cols or []
        datetime_cols = datetime_cols or []
        self.report = {"rows_before": len(df)}
        df.columns = [c.strip().replace(" ", "_") for c in df.columns]
        before = len(df)
        df.drop_duplicates(inplace=True)
        self.report["duplicates_removed"] = before - len(df)
        logger.info(f"去除重复行: {self.report['duplicates_removed']}")
        missing_filled = 0
        for col in numeric_cols:
            if col not in df.columns: continue
            cnt = df[col].isna().sum()
            if cnt == 0: continue
            fill = df[col].median() if NUMERIC_FILL_STRATEGY == "median" else df[col].mean()
            df[col].fillna(fill, inplace=True)
            missing_filled += cnt
        for col in category_cols:
            if col not in df.columns: continue
            cnt = df[col].isna().sum()
            if cnt == 0: continue
            mode_vals = df[col].mode()
            fill = mode_vals.iloc[0] if len(mode_vals) > 0 else "N/A"
            df[col].fillna(fill, inplace=True)
            missing_filled += cnt
        self.report["missing_filled"] = missing_filled
        if OUTLIER_METHOD == "iqr":
            outlier_counts = self._detect_outliers_iqr(df, numeric_cols)
        else:
            outlier_counts = self._detect_outliers_sigma(df, numeric_cols)
        self.report["outliers"] = outlier_counts
        self.report["outlier_method"] = OUTLIER_METHOD
        for col in datetime_cols:
            if col not in df.columns: continue
            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = pd.to_datetime(df[col], errors="coerce")
        self.report["rows_after"] = len(df)
        logger.info(f"清洗完成: {self.report}")
        return df

    def _detect_outliers_sigma(self, df: pd.DataFrame,
                                numeric_cols: List[str]) -> Dict[str, int]:
        """3σ 异常值检测"""
        counts: Dict[str, int] = {}
        for col in numeric_cols:
            if col not in df.columns: continue
            s = df[col].dropna()
            if len(s) < 3: continue
            mu, std = s.mean(), s.std()
            if std == 0: continue
            lo, hi = mu - OUTLIER_SIGMA * std, mu + OUTLIER_SIGMA * std
            cnt = ((df[col] < lo) | (df[col] > hi)).sum()
            if cnt > 0: counts[col] = int(cnt)
        return counts

    def _detect_outliers_iqr(self, df: pd.DataFrame,
                              numeric_cols: List[str]) -> Dict[str, int]:
        """IQR 异常值检测（对偏态分布更鲁棒）"""
        counts: Dict[str, int] = {}
        for col in numeric_cols:
            if col not in df.columns: continue
            s = df[col].dropna()
            if len(s) < 4: continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr_val = q3 - q1
            if iqr_val == 0: continue
            lo, hi = q1 - IQR_MULTIPLIER * iqr_val, q3 + IQR_MULTIPLIER * iqr_val
            cnt = ((df[col] < lo) | (df[col] > hi)).sum()
            if cnt > 0: counts[col] = int(cnt)
        return counts

    def get_quality_summary(self) -> List[str]:
        r = self.report
        lines = []
        lines.append(f"清洗前: {r.get('rows_before',0):,} 行")
        lines.append(f"清洗后: {r.get('rows_after',0):,} 行")
        lines.append(f"删除重复行: {r.get('duplicates_removed',0)}")
        lines.append(f"缺失值填充: {r.get('missing_filled',0)} 个")
        method = r.get("outlier_method", "sigma")
        od = r.get("outliers", {})
        if od:
            total = sum(od.values())
            lines.append(f"异常值标记({method}): {total} 个 字段: {list(od.keys())}")
        return lines
