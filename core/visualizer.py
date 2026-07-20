# -*- coding: utf-8 -*-
import os, re, logging
from typing import Optional, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.config import DEFAULT_DPI, MAX_PIE_CATEGORIES
from utils.exceptions import VisualizeError
from utils.font_helper import setup_chinese
setup_chinese()
sns.set_style("whitegrid")
sns.set_palette("muted")
logger = logging.getLogger(__name__)

class Visualizer:
    """图表引擎：静态 matplotlib + 交互 Plotly 双模式"""

    def __init__(self, output_dir: str, topic: str = "数据分析"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.topic = topic
        self.saved: List[str] = []

    # ── 静态图表 (matplotlib) ──

    def plot_trend(self, df: pd.DataFrame, time_col: str, value_col: str,
                   group_col: Optional[str] = None) -> Optional[str]:
        try:
            fig, ax = plt.subplots(figsize=(12, 5))
            if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
                df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
            if group_col and group_col in df.columns:
                for name, grp in df.groupby(group_col):
                    gs = grp.sort_values(time_col)
                    ax.plot(gs[time_col], gs[value_col], marker="o", ms=3, label=str(name), alpha=0.8)
                ax.legend(title=group_col, fontsize=8)
            else:
                ds = df.sort_values(time_col)
                ax.plot(ds[time_col], ds[value_col], marker="o", ms=3, color="#2C7BB6")
            ax.set_title(f"{self.topic} - 时间趋势", fontsize=14, fontweight="bold")
            ax.set_xlabel(time_col); ax.set_ylabel(value_col)
            fig.autofmt_xdate()
            return self._save(fig, "trend")
        except Exception as e:
            logger.error(f"趋势图失败: {e}")
            return None

    def plot_bar(self, df: pd.DataFrame, group_col: str, value_col: str,
                 top_n: int = 15) -> Optional[str]:
        try:
            agg = df.groupby(group_col)[value_col].sum().sort_values(ascending=False).head(top_n)
            fig, ax = plt.subplots(figsize=(10, 5))
            colors = sns.color_palette("viridis", len(agg))
            ax.barh(agg.index.astype(str)[::-1], agg.values[::-1], color=colors[::-1])
            ax.set_title(f"{self.topic} - {group_col} 对比", fontsize=14, fontweight="bold")
            ax.set_xlabel(value_col); ax.set_ylabel(group_col)
            return self._save(fig, "bar")
        except Exception as e:
            logger.error(f"柱状图失败: {e}")
            return None

    def plot_pie(self, df: pd.DataFrame, group_col: str) -> Optional[str]:
        try:
            vc = df[group_col].value_counts()
            if len(vc) > MAX_PIE_CATEGORIES:
                return None
            fig, ax = plt.subplots(figsize=(7, 7))
            colors = sns.color_palette("pastel", len(vc))
            ax.pie(vc.values, labels=vc.index.astype(str), autopct="%1.1f%%",
                   startangle=140, colors=colors, pctdistance=0.82)
            ax.add_artist(plt.Circle((0, 0), 0.55, fc="white"))
            ax.set_title(f"{self.topic} - {group_col} 占比", fontsize=14, fontweight="bold")
            return self._save(fig, "pie")
        except Exception as e:
            logger.error(f"饼图失败: {e}")
            return None

    def plot_distribution(self, df: pd.DataFrame,
                          numeric_cols: List[str]) -> Optional[str]:
        try:
            valid = [c for c in numeric_cols if c in df.columns]
            if not valid:
                return None
            n = len(valid); cols = min(3, n); rows = int(np.ceil(n / cols))
            fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3.5*rows))
            axes_f = [axes] if n == 1 else axes.flatten()
            for i, c in enumerate(valid):
                axes_f[i].hist(df[c].dropna(), bins=40, color="#5D9CEC", edgecolor="white", alpha=0.85)
                axes_f[i].set_title(c, fontsize=11)
            for j in range(i+1, len(axes_f)):
                axes_f[j].set_visible(False)
            fig.suptitle(f"{self.topic} - 数值分布", fontsize=14, fontweight="bold")
            fig.tight_layout()
            return self._save(fig, "dist")
        except Exception as e:
            logger.error(f"分布图失败: {e}")
            return None

    def plot_heatmap(self, df: pd.DataFrame,
                     numeric_cols: List[str]) -> Optional[str]:
        try:
            valid = [c for c in numeric_cols if c in df.columns]
            if len(valid) < 2:
                return None
            corr = df[valid].corr()
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                        square=True, linewidths=0.5, ax=ax)
            ax.set_title(f"{self.topic} - 相关性热力图", fontsize=14, fontweight="bold")
            return self._save(fig, "heatmap")
        except Exception as e:
            logger.error(f"热力图失败: {e}")
            return None

    # ── 交互图表 (Plotly) ──

    def plot_trend_plotly(self, df: pd.DataFrame, time_col: str, value_col: str,
                          group_col: Optional[str] = None) -> Optional[go.Figure]:
        try:
            if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
                df = df.copy()
                df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
            if group_col and group_col in df.columns:
                fig = px.line(df.sort_values(time_col), x=time_col, y=value_col,
                              color=group_col, markers=True,
                              title=f"{self.topic} - 时间趋势（按{group_col}）")
            else:
                fig = px.line(df.sort_values(time_col), x=time_col, y=value_col,
                              markers=True, title=f"{self.topic} - 时间趋势")
            fig.update_layout(hovermode="x unified", template="plotly_white",
                              height=450, margin=dict(l=40, r=20, t=60, b=40))
            return fig
        except Exception as e:
            logger.error(f"Plotly 趋势图失败: {e}")
            return None

    def plot_bar_plotly(self, df: pd.DataFrame, group_col: str, value_col: str,
                        top_n: int = 15) -> Optional[go.Figure]:
        try:
            agg = df.groupby(group_col)[value_col].sum().sort_values(ascending=True).tail(top_n)
            fig = px.bar(x=agg.values, y=agg.index.astype(str), orientation="h",
                         title=f"{self.topic} - {group_col} 对比（Top {top_n}）",
                         labels={"x": value_col, "y": group_col},
                         color=agg.values, color_continuous_scale="viridis")
            fig.update_layout(template="plotly_white",
                              height=max(350, 25 * len(agg)),
                              margin=dict(l=40, r=20, t=60, b=40),
                              coloraxis_showscale=False)
            return fig
        except Exception as e:
            logger.error(f"Plotly 柱状图失败: {e}")
            return None

    def plot_pie_plotly(self, df: pd.DataFrame, group_col: str) -> Optional[go.Figure]:
        try:
            vc = df[group_col].value_counts()
            if len(vc) > MAX_PIE_CATEGORIES:
                return None
            fig = px.pie(names=vc.index.astype(str), values=vc.values,
                         title=f"{self.topic} - {group_col} 占比", hole=0.4)
            fig.update_traces(textposition="inside", textinfo="percent+label")
            fig.update_layout(template="plotly_white", height=450,
                              margin=dict(l=20, r=20, t=60, b=20))
            return fig
        except Exception as e:
            logger.error(f"Plotly 饼图失败: {e}")
            return None

    def plot_distribution_plotly(self, df: pd.DataFrame,
                                  numeric_cols: List[str]) -> Optional[go.Figure]:
        try:
            valid = [c for c in numeric_cols if c in df.columns]
            if not valid:
                return None
            n = len(valid); cols = min(3, n); rows = int(np.ceil(n / cols))
            fig = make_subplots(rows=rows, cols=cols,
                                subplot_titles=[f"{c} 分布" for c in valid])
            for i, c in enumerate(valid):
                row = i // cols + 1; col = i % cols + 1
                fig.add_trace(
                    go.Histogram(x=df[c].dropna(), nbinsx=40,
                                 marker_color="#5D9CEC", name=c),
                    row=row, col=col)
            fig.update_layout(title_text=f"{self.topic} - 数值分布",
                              template="plotly_white", height=300 * rows,
                              showlegend=False,
                              margin=dict(l=40, r=20, t=60, b=40))
            return fig
        except Exception as e:
            logger.error(f"Plotly 分布图失败: {e}")
            return None

    def plot_heatmap_plotly(self, df: pd.DataFrame,
                             numeric_cols: List[str]) -> Optional[go.Figure]:
        try:
            valid = [c for c in numeric_cols if c in df.columns]
            if len(valid) < 2:
                return None
            corr = df[valid].corr()
            fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                            title=f"{self.topic} - 相关性热力图")
            fig.update_layout(template="plotly_white", height=550,
                              margin=dict(l=40, r=20, t=60, b=40))
            return fig
        except Exception as e:
            logger.error(f"Plotly 热力图失败: {e}")
            return None

    def plot_interactive(self, df: pd.DataFrame, chart_type: str,
                         **params) -> Optional[go.Figure]:
        tc = params.get("time_col"); vc = params.get("value_col")
        gc = params.get("group_col"); nc = params.get("numeric_cols")
        if chart_type in ("trend", "auto") and tc and vc:
            fig = self.plot_trend_plotly(df, tc, vc, gc)
            if fig: return fig
        if chart_type in ("bar", "auto") and gc and vc:
            fig = self.plot_bar_plotly(df, gc, vc)
            if fig: return fig
        if chart_type in ("pie", "auto") and gc:
            fig = self.plot_pie_plotly(df, gc)
            if fig: return fig
        if chart_type in ("dist", "auto") and nc:
            fig = self.plot_distribution_plotly(df, nc)
            if fig: return fig
        if chart_type in ("heatmap", "auto") and nc and len(nc) >= 2:
            fig = self.plot_heatmap_plotly(df, nc)
            if fig: return fig
        return None

    def _save(self, fig, suffix: str) -> str:
        name = re.sub(r'[\\/*?:"<>|]', "_", suffix)
        fp = os.path.join(self.output_dir, f"{self.topic}_{name}.png").replace(" ", "_")
        fig.savefig(fp, dpi=DEFAULT_DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        self.saved.append(fp)
        logger.info(f"图表保存: {fp}")
        return fp
