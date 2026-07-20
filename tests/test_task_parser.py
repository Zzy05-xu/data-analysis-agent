# -*- coding: utf-8 -*-
"""TaskParser 单元测试：规则解析 + 缓存"""
import pytest
from agent.task_parser import TaskParser


class TestTaskParser:

    def setup_method(self):
        self.parser = TaskParser()
        self.nums = ["销售额", "利润", "数量"]
        self.cats = ["地区", "产品类别"]
        self.dts = ["订单日期"]

    def test_parse_empty_returns_default(self):
        steps = self.parser.parse("", self.nums, self.cats, self.dts)
        assert len(steps) >= 3
        assert steps[0]["action"] == "load"

    def test_parse_trend_keyword(self):
        steps = self.parser.parse("分析销售额的时间趋势", self.nums, self.cats, self.dts)
        actions = [s["action"] for s in steps]
        assert "load" in actions
        assert "clean" in actions
        assert "trend" in actions

    def test_parse_group_keyword(self):
        steps = self.parser.parse("按地区统计销售额", self.nums, self.cats, self.dts)
        actions = [s["action"] for s in steps]
        assert "group_aggregate" in actions

    def test_parse_correlation_keyword(self):
        steps = self.parser.parse("分析销售额和利润的相关性", self.nums, self.cats, self.dts)
        actions = [s["action"] for s in steps]
        assert "correlation" in actions

    def test_parse_visualize_keyword(self):
        steps = self.parser.parse("画一张销售趋势图", self.nums, self.cats, self.dts)
        actions = [s["action"] for s in steps]
        assert "visualize" in actions

    def test_rule_cache_miss_then_hit(self):
        text = "按地区分析销售额占比"
        steps1 = self.parser.parse(text, self.nums, self.cats, self.dts)
        steps2 = self.parser.parse(text, self.nums, self.cats, self.dts)
        assert steps1 == steps2

    def test_find_col_exact_match(self):
        result = TaskParser._find_col("按地区分组的销售额", ["地区", "产品类别"])
        assert result == "地区"
