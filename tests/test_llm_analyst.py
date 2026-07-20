# -*- coding: utf-8 -*-
"""LLMAnalyst 单元测试"""
import pytest
import pandas as pd
import numpy as np
from core.llm_analyst import LLMAnalyst


class TestLLMAnalyst:

    def setup_method(self):
        self.analyst = LLMAnalyst()
        self.df = pd.DataFrame({
            "地区": ["北京","上海","广州","北京","上海","广州"] * 10,
            "销售额": np.random.randint(100, 1000, 60),
            "利润": np.random.randint(10, 500, 60),
            "订单日期": pd.date_range("2024-01-01", periods=60, freq="D"),
        })
        self.nums = ["销售额", "利润"]
        self.cats = ["地区"]
        self.dts = ["订单日期"]
        self.profile = {"file_name":"test.csv","rows":60,"cols":4,"memory_mb":0.01}

    def test_build_schema(self):
        text = self.analyst._build_schema(self.df, self.nums, self.cats, self.dts, self.profile)
        assert "test.csv" in text
        assert "销售额" in text
        assert "地区" in text
        assert "60" in text

    def test_build_sample(self):
        text = self.analyst._build_sample(self.df)
        assert "地区" in text
        assert len(text.split("\n")) >= 2

    def test_format_findings(self):
        findings = {"均值": 123.456, "总数": 5000, "列表": [1, 2, 3]}
        text = self.analyst._format_findings(findings)
        assert "123.4560" in text
        assert "5000" in text
        assert "[1, 2, 3]" in text

    def test_execute_sandbox_simple(self):
        code = "findings = {'总数': len(df), '平均销售额': df['销售额'].mean()}"
        findings, figures = self.analyst._execute_sandbox(code, self.df)
        assert findings["总数"] == 60
        assert "平均销售额" in findings
        assert isinstance(figures, list)

    def test_execute_sandbox_with_error(self):
        code = "findings = {'结果': df['不存在的列'].mean()}"
        findings, figures = self.analyst._execute_sandbox(code, self.df)
        assert "执行错误" in findings

    def test_reset_clears_state(self):
        self.analyst.last_code = "test"
        self.analyst.last_insights = "test"
        self.analyst.last_findings = {"a": 1}
        self.analyst.reset()
        assert self.analyst.last_code == ""
        assert self.analyst.last_insights == ""
        assert self.analyst.last_findings == {}
