# -*- coding: utf-8 -*-
import os, logging
from typing import List, Dict, Any, Optional, Tuple, Callable
import pandas as pd
from agent.task_parser import TaskParser
from core.data_loader import DataLoader
from core.data_cleaner import DataCleaner
from core.analyzer import Analyzer
from core.visualizer import Visualizer
from core.reporter import Reporter
from core.llm_analyst import LLMAnalyst
from utils.config import OUTPUT_DIR
logger = logging.getLogger(__name__)

Result = Tuple[Dict[str, Any], Any]
ActionHandler = Callable[[Dict[str, Any], str], Result]


class Scheduler:
    """任务调度器：规则模式 + 智能模式 (LLM 驱动) 双模式"""

    def __init__(self):
        self.parser = TaskParser()
        self.loader = DataLoader()
        self.cleaner = DataCleaner()
        self.analyzer = Analyzer()
        self.visualizer: Optional[Visualizer] = None
        self.reporter = Reporter()
        self.llm_analyst = LLMAnalyst()
        self.ctx: Dict[str, Any] = {
            "loaded": False, "cleaned": False,
            "nums": [], "cats": [], "dts": [],
            "saved": [], "results": {}, "profile": {},
            "llm_insights": "", "llm_code": "", "llm_findings": {},
        }
        self._dispatch_map: Dict[str, ActionHandler] = {
            "load": self._handle_load,
            "clean": self._handle_clean,
            "describe": self._handle_describe,
            "group_aggregate": self._handle_group,
            "trend": self._handle_trend,
            "correlation": self._handle_corr,
            "distribution": self._handle_dist,
            "proportion": self._handle_prop,
            "top_n": self._handle_group,
            "visualize": self._handle_viz,
            "export": self._handle_export,
        }

    # ── 规则模式（原有） ──

    def execute(self, text: str, file_path: Optional[str] = None) -> List[Dict[str, Any]]:
        logs: List[Dict[str, Any]] = []
        if file_path and not self.ctx["loaded"]:
            log, ok = self._load(file_path)
            logs.append(log)
            if not ok: return logs
        steps = self.parser.parse(text, self.ctx["nums"], self.ctx["cats"], self.ctx["dts"])
        for s in steps:
            log, _ = self._dispatch(s.get("action",""), s.get("params",{}), s.get("reason",""))
            logs.append(log)
        return logs

    # ── 智能模式（LLM 驱动） ──

    def analyze_smart(self, question: str) -> Dict[str, Any]:
        """LLM 智能分析：自动生成代码 → 执行 → 生成洞察"""
        if self.loader.df is None:
            return {"error": "请先上传数据文件"}
        if not self.ctx["cleaned"]:
            self.cleaner.clean(self.loader.df, self.ctx["nums"],
                               self.ctx["cats"], self.ctx["dts"])
            self.ctx["cleaned"] = True
        result = self.llm_analyst.analyze(
            question=question,
            df=self.loader.df,
            numeric_cols=self.ctx["nums"],
            category_cols=self.ctx["cats"],
            datetime_cols=self.ctx["dts"],
            data_profile=self.ctx.get("profile", {}),
        )
        self.ctx["llm_code"] = result.get("code", "")
        self.ctx["llm_findings"] = result.get("findings", {})
        self.ctx["llm_insights"] = result.get("insights", "")
        saved = result.get("figures", [])
        self.ctx["saved"].extend(saved)
        self.ctx["results"]["smart_analysis"] = result
        return result

    def _dispatch(self, action: str, params: Dict[str, Any], reason: str) -> Result:
        handler = self._dispatch_map.get(action)
        if handler:
            try: return handler(params, reason)
            except Exception as e:
                logger.exception(f"执行失败: {action}")
                return {"status":"error","msg":f"失败: {e}","reason":reason}, None
        return {"status":"warning","msg":f"未知操作: {action}","reason":reason}, None

    def _load(self, fp: str) -> Tuple[Dict[str, Any], bool]:
        try:
            self.loader.load(fp)
            self.ctx["loaded"] = True; self.ctx["cleaned"] = False
            p = self.loader.get_profile()
            n, c, d = self.loader.classify_columns()
            self.ctx.update(nums=n, cats=c, dts=d, profile=p)
            msg = f"OK: {p['file_name']} {p['rows']:,}x{p['cols']} | 数值:{n} 分类:{c} 时间:{d}"
            return {"status":"success","msg":msg,"data":p,"reason":"加载"}, True
        except Exception as e:
            return {"status":"error","msg":str(e),"reason":"加载"}, False

    def _handle_load(self, params, reason): return {"status":"info","msg":"已加载","reason":reason}, None

    def _handle_clean(self, params, reason):
        if self.ctx["cleaned"]: return {"status":"info","msg":"已清洗","reason":reason}, None
        self.cleaner.clean(self.loader.df, self.ctx["nums"], self.ctx["cats"], self.ctx["dts"])
        self.ctx["cleaned"] = True
        s = self.cleaner.get_quality_summary()
        return {"status":"success","msg":"CLEAN: "+" | ".join(s),"data":s,"reason":reason}, None

    def _handle_describe(self, params, reason):
        if not self.ctx["cleaned"]: self._handle_clean({},"auto")
        self.analyzer.set_data(self.loader.df)
        ns = self.analyzer.describe_numeric(self.ctx["nums"])
        cs = self.analyzer.describe_category(self.ctx["cats"])
        r = {"numeric": ns, "category": cs}
        self.ctx["results"]["describe"] = r
        msg = "STATS done\n" + (ns.to_string() if ns is not None else "")
        return {"status":"success","msg":msg,"data":r,"reason":reason}, r

    def _handle_group(self, params, reason):
        gc = params.get("group_col", self.ctx["cats"][0] if self.ctx["cats"] else None)
        vc = params.get("value_col", self.ctx["nums"][0] if self.ctx["nums"] else None)
        ag = params.get("agg","sum"); tn = params.get("n", params.get("top_n",10))
        df = self._get_work_df(); self.analyzer.set_data(df)
        r = self.analyzer.group_aggregate(gc, vc, ag, tn)
        self.ctx["results"]["group"] = r
        return {"status":"success","msg":f"GROUP {gc}->{vc}:\n{r.to_string()}","data":r,"reason":reason}, r

    def _handle_trend(self, params, reason):
        tc = params.get("time_col", self.ctx["dts"][0] if self.ctx["dts"] else None)
        vc = params.get("value_col", self.ctx["nums"][0] if self.ctx["nums"] else None)
        self.analyzer.set_data(self.loader.df)
        r = self.analyzer.trend_analysis(tc, vc)
        self.ctx["results"]["trend"] = r
        m = r.get("月度汇总")
        msg = f"TREND {vc} ~ {tc}\n" + (m.tail(12).to_string() if m is not None else "")
        return {"status":"success","msg":msg,"data":r,"reason":reason}, r

    def _handle_corr(self, params, reason):
        df = self._get_work_df(); self.analyzer.set_data(df)
        c = self.analyzer.correlation_matrix(self.ctx["nums"])
        if c is None: return {"status":"warning","msg":"数值字段不足","reason":reason}, None
        self.ctx["results"]["corr"] = c
        return {"status":"success","msg":f"CORR:\n{c.to_string()}","data":c,"reason":reason}, c

    def _handle_dist(self, params, reason):
        vc = params.get("value_col", self.ctx["nums"][0] if self.ctx["nums"] else None)
        self.analyzer.set_data(self.loader.df)
        d = self.analyzer.distribution(vc); self.ctx["results"]["dist"] = d
        msg = f"DIST {vc}: " + " ".join(f"{k}={v:,.2f}" if isinstance(v,float) else f"{k}={v}" for k,v in d.items())
        return {"status":"success","msg":msg,"data":d,"reason":reason}, d

    def _handle_prop(self, params, reason):
        cc = params.get("cat_col", self.ctx["cats"][0] if self.ctx["cats"] else None)
        self.analyzer.set_data(self.loader.df)
        p = self.analyzer.proportion(cc); self.ctx["results"]["prop"] = p
        msg = f"PROP {cc}: " + " ".join(f"{k}={v:.1f}%" for k,v in p.items())
        return {"status":"success","msg":msg,"data":p,"reason":reason}, p

    def _handle_viz(self, params, reason):
        if self.visualizer is None: self.visualizer = Visualizer(OUTPUT_DIR, "数据分析")
        df = self.loader.get_sample()
        tc=params.get("time_col"); vc=params.get("value_col")
        gc=params.get("group_col"); ct=params.get("chart_type","auto")
        saved: List[str] = []
        if ct in ("auto","trend") and tc and vc:
            fp = self.visualizer.plot_trend(df, tc, vc, gc)
            if fp: saved.append(fp)
        if ct in ("auto","bar") and gc and vc:
            fp = self.visualizer.plot_bar(df, gc, vc)
            if fp: saved.append(fp)
        if ct in ("auto","pie") and gc:
            fp = self.visualizer.plot_pie(df, gc)
            if fp: saved.append(fp)
        if ct in ("auto","dist") and self.ctx["nums"]:
            fp = self.visualizer.plot_distribution(df, self.ctx["nums"])
            if fp: saved.append(fp)
        if ct in ("auto","heatmap") and len(self.ctx["nums"])>=2:
            fp = self.visualizer.plot_heatmap(df, self.ctx["nums"])
            if fp: saved.append(fp)
        self.ctx["saved"].extend(saved)
        return {"status":"success","msg":f"VIZ: {len(saved)} charts\n"+"\n".join(saved),"data":saved,"reason":reason}, saved

    def _handle_export(self, params, reason):
        fp = os.path.join(OUTPUT_DIR, "export.xlsx")
        self.loader.df.to_excel(fp, index=False, engine="openpyxl")
        self.ctx["saved"].append(fp)
        return {"status":"success","msg":f"EXPORT: {fp}","data":fp,"reason":reason}, fp

    def _get_work_df(self) -> pd.DataFrame:
        if self.loader.df is None: raise ValueError("数据未加载")
        if self.loader.is_large:
            sample = self.loader.get_sample()
            logger.info(f"大数据集使用采样: {len(sample)} 行")
            return sample
        return self.loader.df

    # ── 报告 ──

    def final_report(self) -> Tuple[str, str]:
        p = self.ctx.get("profile", {})
        s = self.cleaner.get_quality_summary() if self.ctx["cleaned"] else []
        r = self.ctx.get("results", {})
        sv = self.ctx.get("saved", [])
        insights = self.ctx.get("llm_insights", "")
        txt = self.reporter.generate(p, s, r, sv, llm_insights=insights)
        fp = self.reporter.save(txt, OUTPUT_DIR)
        return txt, fp

    def get_plotly_figure(self, chart_type: str, **params) -> Any:
        if self.visualizer is None: self.visualizer = Visualizer(OUTPUT_DIR, "数据分析")
        df = self.loader.get_sample()
        if df is None: return None
        nc = self.ctx.get("nums", [])
        return self.visualizer.plot_interactive(df, chart_type,
                                                time_col=params.get("time_col"),
                                                value_col=params.get("value_col"),
                                                group_col=params.get("group_col"),
                                                numeric_cols=nc)

    def reset(self):
        self.__init__()
