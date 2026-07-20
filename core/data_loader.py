# -*- coding: utf-8 -*-
import os, logging
from typing import List, Optional, Tuple, Dict, Any
import pandas as pd
import numpy as np
from utils.exceptions import DataLoadError
from utils.config import CSV_SAMPLE_BYTES, LARGE_DATASET_THRESHOLD, SAMPLE_SIZE_DEFAULT
try:
    import chardet
except ImportError:
    chardet = None
logger = logging.getLogger(__name__)

class DataLoader:
    """数据加载器：CSV（自动编码检测）+ Excel（多 Sheet 支持）"""

    def __init__(self):
        self.df: Optional[pd.DataFrame] = None
        self.file_name: str = ""
        self.is_large: bool = False
        self._available_sheets: List[str] = []

    def get_available_sheets(self, file_path: str) -> List[str]:
        """获取 Excel 文件中的所有 Sheet 名称"""
        ext = os.path.splitext(file_path)[1].lower()
        if ext in (".xlsx", ".xls"):
            try:
                xl = pd.ExcelFile(file_path)
                self._available_sheets = xl.sheet_names
                return self._available_sheets
            except Exception:
                return []
        return []

    def load(self, file_path: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
        if not os.path.exists(file_path):
            raise DataLoadError(f"文件不存在: {file_path}")
        ext = os.path.splitext(file_path)[1].lower()
        self.file_name = os.path.basename(file_path)
        logger.info(f"加载文件: {self.file_name}" + (f" [Sheet: {sheet_name}]" if sheet_name else ""))
        if ext == ".csv":
            self.df = self._read_csv(file_path)
        elif ext in (".xlsx", ".xls"):
            if sheet_name:
                self.df = pd.read_excel(file_path, sheet_name=sheet_name)
            else:
                self.df = pd.read_excel(file_path)
        else:
            raise DataLoadError(f"不支持的文件格式: {ext}，仅支持 CSV / Excel")
        self.df.columns = [str(c).strip() for c in self.df.columns]
        self.is_large = len(self.df) > LARGE_DATASET_THRESHOLD
        logger.info(f"加载完成: {len(self.df)} 行 x {len(self.df.columns)} 列 大数据集={self.is_large}")
        return self.df

    def _read_csv(self, path: str) -> pd.DataFrame:
        enc = "utf-8"
        if chardet:
            with open(path, "rb") as f:
                raw = f.read(CSV_SAMPLE_BYTES)
            r = chardet.detect(raw)
            enc = r.get("encoding", "utf-8") or "utf-8"
            logger.info(f"编码检测: {enc}")
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="gbk")

    def get_profile(self) -> Dict[str, Any]:
        if self.df is None:
            return {}
        df = self.df
        rows, cols = df.shape
        mem = df.memory_usage(deep=True).sum() / (1024 * 1024)
        dups = df.duplicated().sum()
        return {"rows": rows, "cols": cols, "memory_mb": round(mem, 2),
                "duplicates": int(dups), "file_name": self.file_name,
                "is_large": self.is_large}

    def classify_columns(self) -> Tuple[List[str], List[str], List[str]]:
        if self.df is None:
            return [], [], []
        nums, cats, dts = [], [], []
        for c in self.df.columns:
            s = self.df[c]
            if pd.api.types.is_datetime64_any_dtype(s):
                dts.append(c)
            elif pd.api.types.is_numeric_dtype(s):
                nums.append(c)
            elif self._is_date_like(s):
                dts.append(c)
            elif s.nunique() / max(len(s), 1) < 0.15 and s.nunique() < 100:
                cats.append(c)
        return nums, cats, dts

    @staticmethod
    def _is_date_like(s: pd.Series) -> bool:
        if not pd.api.types.is_object_dtype(s):
            return False
        try:
            p = pd.to_datetime(s.dropna(), errors="coerce")
            return p.notna().sum() / max(len(s.dropna()), 1) > 0.8
        except Exception:
            return False

    def get_sample(self, n: Optional[int] = None) -> Optional[pd.DataFrame]:
        if self.df is None:
            return None
        limit = n or SAMPLE_SIZE_DEFAULT
        if self.is_large and len(self.df) > limit:
            return self.df.sample(n=min(limit, len(self.df)), random_state=42)
        return self.df.copy()
