# -*- coding: utf-8 -*-
"""智能数据分析 Agent - Streamlit v3.0 (LLM Smart Mode)"""
import os, sys, logging
import streamlit as st
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent.scheduler import Scheduler
from utils.config import LOG_LEVEL, LOG_FORMAT, OUTPUT_DIR
logging.basicConfig(level=getattr(logging, LOG_LEVEL, "INFO"), format=LOG_FORMAT)

st.set_page_config(page_title="智能数据分析Agent", page_icon="📊", layout="wide")

if "scheduler" not in st.session_state: st.session_state.scheduler = Scheduler()
if "logs" not in st.session_state: st.session_state.logs = []
if "file_uploaded" not in st.session_state: st.session_state.file_uploaded = False
if "tmp_path" not in st.session_state: st.session_state.tmp_path = None
if "selected_sheet" not in st.session_state: st.session_state.selected_sheet = None
if "plotly_fig" not in st.session_state: st.session_state.plotly_fig = None
if "smart_result" not in st.session_state: st.session_state.smart_result = None

sch = st.session_state.scheduler

with st.sidebar:
    st.title("📊 数据分析Agent")
    st.markdown("---")
    st.subheader("📧 上传数据")
    uploaded = st.file_uploader("支持 CSV / Excel", type=["csv","xlsx","xls"])
    if uploaded:
        tmp_dir = os.path.join(OUTPUT_DIR, "uploads")
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_path = os.path.join(tmp_dir, uploaded.name)
        with open(tmp_path, "wb") as f: f.write(uploaded.getbuffer())
        sheets = sch.loader.get_available_sheets(tmp_path) if tmp_path.lower().endswith((".xlsx",".xls")) else []
        if len(sheets) > 1:
            st.session_state.selected_sheet = st.selectbox("📑 选择工作表", sheets, index=0)
        else:
            st.session_state.selected_sheet = None
        if not st.session_state.file_uploaded or st.session_state.tmp_path != tmp_path:
            sch.reset()
            sch._load(tmp_path)
            p = sch.ctx.get("profile", {})
            log_msg = f"✅ OK: {p.get('file_name','')} {p.get('rows',0):,}行"
            st.success(log_msg)
            st.session_state.file_uploaded = True
            st.session_state.tmp_path = tmp_path
            st.session_state.logs = [{"status":"success","msg":log_msg,"reason":"加载"}]
            st.session_state.smart_result = None
            st.session_state.plotly_fig = None
    st.markdown("---")
    st.subheader("⚙️ 设置")
    analysis_mode = st.radio("分析模式",
        ["🚀 智能模式 (LLM)", "📋 规则模式 (快速)"], index=0,
        help="智能模式：LLM自动编写分析代码并生成洞察 | 规则模式：关键词匹配预置分析"
    )
    if "规则" in analysis_mode:
        chart_mode = st.radio("图表模式", ["静态 (PNG)", "交互 (Plotly)"], index=1)
    if st.button("🔄 重置会话", use_container_width=True):
        sch.reset()
        for k in ["logs","file_uploaded","tmp_path","selected_sheet","plotly_fig","smart_result"]:
            st.session_state[k] = [] if k == "logs" else (None if k != "file_uploaded" else False)
        st.rerun()
    if st.session_state.get("saved_files"):
        st.markdown("---")
        st.subheader("📧 输出文件")
        for fp in st.session_state.saved_files:
            if os.path.exists(fp):
                with open(fp, "rb") as ff:
                    st.download_button(f"📜 {os.path.basename(fp)}", ff, os.path.basename(fp))

st.title("🤖 智能数据分析 Agent")
st.caption("上传数据后，用自然语言提问——LLM将自动编写分析代码、执行计算、生成业务洞察")

if not st.session_state.file_uploaded:
    st.info("👈 请先在左侧上传数据文件 (CSV / Excel)")
else:
    p = sch.ctx.get("profile", {})
    if p:
        with st.expander("📊 数据概览", expanded=False):
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("行数", f"{p.get('rows',0):,}")
            c2.metric("列数", p.get("cols", 0))
            c3.metric("内存", f"{p.get('memory_mb',0):.1f} MB")
            c4.metric("重复行", p.get("duplicates", 0))
            st.text(f"数值字段: {sch.ctx.get('nums',[])}")
            st.text(f"分类字段: {sch.ctx.get('cats',[])}")
            st.text(f"时间字段: {sch.ctx.get('dts',[])}")
            df_head = sch.loader.df.head(50) if sch.loader.df is not None else None
            if df_head is not None: st.dataframe(df_head, use_container_width=True)

    with st.form("chat_form"):
        hint = "例如：按地区分析销售情况并找异常值 / 分析月度趋势 / 各品类利润对比"
        user_input = st.text_area("💬 输入分析需求", placeholder=hint, height=80, label_visibility="collapsed")
        submitted = st.form_submit_button("🚀 开始分析", use_container_width=True)

    if submitted and user_input.strip():
        is_smart = "智能" in analysis_mode
        with st.spinner("🧠 LLM 正在分析数据..." if is_smart else "Agent 正在分析..."):
            if is_smart:
                result = sch.analyze_smart(user_input.strip())
                st.session_state.smart_result = result
                n_findings = len(result.get("findings", {}))
                st.session_state.logs = [{
                    "status": "success",
                    "msg": f"智能分析完成，生成 {n_findings} 个发现",
                    "reason": "智能分析"
                }]
                fig = sch.get_plotly_figure(chart_type="auto",
                    time_col=sch.ctx["dts"][0] if sch.ctx["dts"] else None,
                    value_col=sch.ctx["nums"][0] if sch.ctx["nums"] else None,
                    group_col=sch.ctx["cats"][0] if sch.ctx["cats"] else None)
                st.session_state.plotly_fig = fig
            else:
                new_logs = sch.execute(user_input.strip())
                st.session_state.logs.extend(new_logs)
                if "交互" in chart_mode:
                    fig = sch.get_plotly_figure(chart_type="auto",
                        time_col=sch.ctx["dts"][0] if sch.ctx["dts"] else None,
                        value_col=sch.ctx["nums"][0] if sch.ctx["nums"] else None,
                        group_col=sch.ctx["cats"][0] if sch.ctx["cats"] else None)
                    st.session_state.plotly_fig = fig
            txt, rp = sch.final_report()
            st.session_state.saved_files = sch.ctx.get("saved", [])
            st.session_state.saved_files.append(rp)
        st.rerun()

    if st.session_state.smart_result is not None:
        result = st.session_state.smart_result
        if result.get("error"):
            st.error(f"❌ {result['error']}")
        else:
            if result.get("insights"):
                st.markdown("---")
                st.subheader("💡 分析洞察")
                st.markdown(result["insights"])
            if result.get("findings"):
                with st.expander("📋 分析结果详情", expanded=False):
                    for k, v in result["findings"].items():
                        if isinstance(v, pd.DataFrame):
                            st.text(f"【{k}】")
                            st.dataframe(v, use_container_width=True)
                        elif isinstance(v, pd.Series):
                            st.text(f"【{k}】")
                            st.dataframe(v, use_container_width=True)
                        elif isinstance(v, (int, float)):
                            st.metric(k, f"{v:,.2f}" if isinstance(v, float) else f"{v:,}")
                        else:
                            st.text(f"{k}: {v}")
            if result.get("code"):
                with st.expander("🔍 查看 LLM 生成的分析代码", expanded=False):
                    st.code(result["code"], language="python")
            if result.get("figures"):
                st.markdown("---")
                st.subheader("📈 分析图表")
                for fp in result["figures"]:
                    if os.path.exists(fp):
                        st.image(fp)
    elif st.session_state.plotly_fig is not None:
        st.markdown("---")
        st.subheader("📈 交互图表")
        st.plotly_chart(st.session_state.plotly_fig, use_container_width=True)

    if st.session_state.logs:
        st.markdown("---")
        st.subheader("📝 执行过程")
        for i, log in enumerate(st.session_state.logs):
            status = log.get("status","info")
            msg = log.get("msg","")
            reason = log.get("reason","")
            icon = {"success":"✅","error":"❌","warning":"⚠️","info":"ℹ️"}.get(status,"ℹ️")
            label = f"{icon} [{status.upper()}] {reason}" if reason else f"{icon} [{status.upper()}]"
            with st.expander(label, expanded=(i==len(st.session_state.logs)-1)):
                st.text(msg)
                data = log.get("data")
                if data is not None:
                    if isinstance(data, pd.DataFrame):
                        st.dataframe(data, use_container_width=True)
                    elif isinstance(data, str) and data.endswith(".png"):
                        st.image(data)
                    elif isinstance(data, list) and all(isinstance(x,str) and x.endswith(".png") for x in data):
                        for img in data: st.image(img)

st.markdown("---")
st.caption("💡 提示：智能模式下LLM可自由组合分析方法，提问越具体洞察越精准")