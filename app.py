import matplotlib.pyplot as plt
import streamlit as st

from core.ak_fetcher import fetch_market_bundle
from core.analyzer import (
    build_footer,
    check_watchlist_anomalies,
    generate_with_gemini_retry,
    is_a_share_trading_day,
    rule_based_fallback,
)

st.set_page_config(page_title="AI 量化游资系统", layout="wide")
st.title("⚡ AI 自动化 A 股短线量化中枢（免费版）")

gemini_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""

is_trading, cal_reason = is_a_share_trading_day()
st.caption(f"交易日历判定: {'交易日' if is_trading else '非交易日'} ({cal_reason})")

if st.sidebar.button("🔄 清理行情缓存"):
    st.cache_data.clear()
    st.session_state.pop("last_snapshot", None)
    st.sidebar.success("缓存已清空")


@st.cache_data(ttl=60, show_spinner=False)
def cached_market_bundle():
    return fetch_market_bundle()


wl_input = st.text_input("自选股代码（逗号分隔）", value="600519,000001")
if st.button("🚀 拉取盘面与自选异动"):
    with st.spinner("📡 抓取指数与板块数据..."):
        bundle = cached_market_bundle()
    symbols = [s.strip() for s in wl_input.split(",") if s.strip()]
    anomalies, wl_errors = check_watchlist_anomalies(symbols)
    table_txt = bundle.industry_df.head(10).to_string(index=False) if bundle.industry_df is not None else "无"
    prompt = f"请基于以下板块数据输出客观盘面观察与风控提示：\n{table_txt}"
    text, mode = generate_with_gemini_retry(prompt, api_key=gemini_key)
    body = text if mode == "gemini" else rule_based_fallback(bundle, "manual", anomalies)
    st.session_state["last_snapshot"] = {
        "bundle": bundle,
        "anomalies": anomalies,
        "wl_errors": wl_errors,
        "body": body,
        "mode": mode,
    }

snap = st.session_state.get("last_snapshot")
if snap:
    bundle = snap["bundle"]
    for level, msg in bundle.logs:
        getattr(st, level if level in ("info", "warning", "error") else "info")(msg)

    if bundle.index_df is not None and not bundle.index_df.empty:
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(bundle.index_df.index, bundle.index_df["收盘"], color="#d62728", linewidth=2)
        ax.set_title("近90日上证指数走势")
        ax.grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig)
        plt.close(fig)

    if bundle.industry_df is not None and not bundle.industry_df.empty:
        st.dataframe(bundle.industry_df, use_container_width=True)

    if snap["anomalies"]:
        st.subheader("自选股资金流异动")
        for a in snap["anomalies"]:
            st.write(a.to_line())

    st.markdown(snap["body"] + build_footer(bundle, "vip", snap["mode"], snap["wl_errors"]))
