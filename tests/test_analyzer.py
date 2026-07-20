# -*- coding: utf-8 -*-
"""Analyzer 单元测试"""
import pytest
import pandas as pd
import numpy as np
from core.analyzer import Analyzer


class TestAnalyzer:

    def setup_method(self):
        self.analyzer = Analyzer()
        self.df = pd.DataFrame({
            "地区": ["北京", "上海", "北京", "广州", "上海"] * 20,
            "销售额": np.random.randint(100, 1000, 100),
            "利润": np.random.randint(10, 500, 100),
            "类别": ["A", "B", "C", "A", "B"] * 20,
        })
        self.analyzer.set_data(self.df)

    def test_describe_numeric(self):
        result = self.analyzer.describe_numeric(["销售额", "利润"])
        assert result is not None
        assert "销售额" in result.index
        assert "利润" in result.index

    def test_describe_category(self):
        result = self.analyzer.describe_category(["地区", "类别"])
        assert len(result) == 2

    def test_group_aggregate(self):
        result = self.analyzer.group_aggregate("地区", "销售额", "sum", 5)
        assert len(result) <= 5
        assert result.iloc[0] >= result.iloc[-1]

    def test_correlation_matrix(self):
        result = self.analyzer.correlation_matrix(["销售额", "利润"])
        assert result is not None
        assert result.shape == (2, 2)

    def test_distribution(self):
        result = self.analyzer.distribution("销售额")
        assert "均值" in result
        assert "标准差" in result

    def test_proportion(self):
        result = self.analyzer.proportion("地区")
        assert result is not None
        assert abs(result.sum() - 100.0) < 1.0

    def test_group_missing_col_raises(self):
        from utils.exceptions import AnalysisError
        with pytest.raises(AnalysisError):
            self.analyzer.group_aggregate("不存在的字段", "销售额", "sum")
