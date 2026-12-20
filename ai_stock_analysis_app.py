import time
from datetime import datetime

import akshare as ak
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from google import genai

# =============================== 页面与配置 ===============================
st.set_page_config(page_title="AI 量化游资系统", layout="wide")

GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
LLM_MODEL = "gemini-2.5-flash"

client = None
if GEMINI_API_KEY:
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception as e:
        st.error(f"Gemini API 客户端初始化失败: {e}")


# ----------------- I. 接口兼容层与缓存数据抓取 (Akshare) -----------------

def _infer_market(symbol: str) -> str:
    """根据 6 位 A 股代码推断市场标识 (sh / sz / bj)"""
    if symbol.startswith(("6", "9")):
        return "sh"
    if symbol.startswith(("0", "2", "3")):
        return "sz"
    return "bj"


def _call_ak_compat(names, **kwargs):
    """按顺序尝试新/旧 AKShare 接口名，并兼容常见参数签名差异"""
    last_exc = None
    found_any = False

    for name in names:
        fn = getattr(ak, name, None)
        if fn is None:
            continue
        found_any = True

        # 1) 完整参数尝试
        try:
            return fn(**kwargs), name
        except TypeError as e:
            last_exc = e
            # 2) 常见参数名降级（如 symbol -> stock / index）
            fallback_kwargs = dict(kwargs)
            if "symbol" in fallback_kwargs and "stock" not in fallback_kwargs:
                val = fallback_kwargs.pop("symbol")
                for alt_key in ("stock", "index"):
                    try:
                        return fn(**{**fallback_kwargs, alt_key: val}), name
                    except TypeError as e2:
                        last_exc = e2
            # 3) 无参兜底（部分实时快照接口）
            if not kwargs:
                try:
                    return fn(), name
                except Exception as e3:
                    last_exc = e3
        except Exception as e:
            last_exc = e

    if not found_any:
        raise AttributeError(f"当前 AKShare 版本未找到任何候选接口: {names}")
    raise RuntimeError(f"接口 {names} 调用失败: {last_exc}")


def _normalize_index_df(df: pd.DataFrame) -> pd.DataFrame:
    """统一指数日期索引与收盘/成交量列名"""
    out = df.copy()
    date_col = next(
        (c for c in ("日期", "date", "时间", "timestamp") if c in out.columns),
        None,
    )
    if date_col:
        out[date_col] = pd.to_datetime(out[date_col])
        out.sort_values(date_col, ascending=True, inplace=True)
        out.set_index(date_col, inplace=True)

    rename_map = {
        "close": "收盘",
        "最新价": "收盘",
        "volume": "成交量",
        "成交额": "成交量",
    }
    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})

    if "收盘" not in out.columns:
        raise KeyError(f"缺少收盘价列，实际列为: {list(out.columns)}")
    if "成交量" not in out.columns:
        out["成交量"] = 0
    return out[["收盘", "成交量"]].tail(90)


def _normalize_industry_df(df: pd.DataFrame) -> pd.DataFrame:
    """统一行业板块列名并取涨幅 Top 15"""
    out = df.copy()
    alias_map = {
        "名称": ["名称", "板块名称", "行业", "name"],
        "涨跌幅": ["涨跌幅", "涨跌幅(%)", "pct_chg", "change_percent"],
        "总市值": ["总市值", "总市值(亿)", "market_cap"],
        "换手率": ["换手率", "换手率(%)", "turnover"],
    }
    selected = {}
    for target, candidates in alias_map.items():
        matched = next((c for c in candidates if c in out.columns), None)
        if matched is None:
            raise KeyError(f"板块接口缺少 {target} 相关列，实际列为: {list(out.columns)}")
        selected[target] = out[matched]

    norm = pd.DataFrame(selected)
    norm["涨跌幅"] = pd.to_numeric(norm["涨跌幅"], errors="coerce")
    return (
        norm.dropna(subset=["涨跌幅"])
        .sort_values(by="涨跌幅", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )


@st.cache_data(ttl=60, show_spinner=False)
def get_market_summary_data():
    """
    获取大盘和行业板块数据 (Akshare 兼容调用 + 60s 缓存)
    返回: (index_data, industry_df, logs)
    """
    logs = []
    today = datetime.now().strftime("%Y%m%d")
    start_date_ak = (datetime.now() - pd.Timedelta(days=90)).strftime("%Y%m%d")

    # === 1. 获取上证指数 K 线 (东方财富新接口优先，新浪新接口备用) ===
    index_data = None
    try:
        raw_df, used_api = _call_ak_compat(
            ["index_zh_hist_em", "index_zh_a_hist"],
            symbol="000001",
            period="daily",
            start_date=start_date_ak,
            end_date=today,
        )
        if raw_df is None or raw_df.empty:
            raise ValueError("东方财富指数接口返回空数据")
        index_data = _normalize_index_df(raw_df)
        logs.append(("info", f"✅ 上证指数数据获取成功 ({used_api})"))
    except Exception as e_em:
        logs.append(("warning", f"东方财富指数接口异常 ({e_em})，切换至新浪备用..."))
        try:
            time.sleep(0.5)
            raw_df, used_api = _call_ak_compat(
                ["index_zh_daily_sina", "stock_zh_index_daily"],
                symbol="sh000001",
            )
            if raw_df is None or raw_df.empty:
                raise ValueError("新浪指数接口返回空数据")
            index_data = _normalize_index_df(raw_df)
            logs.append(("info", f"✅ 上证指数数据获取成功 ({used_api})"))
        except Exception as e_sina:
            logs.append(("error", f"获取上证指数失败 (所有接口均已尝试): {e_sina}"))
            index_data = None

    # === 2. 获取行业板块实时盘口 ===
    industry_df = None
    last_board_err = None
    for attempt in range(3):
        try:
            board_raw, used_board_api = _call_ak_compat(
                ["stock_board_industry_spot_em", "stock_board_industry_summary_ths"]
            )
            if board_raw is None or board_raw.empty:
                raise ValueError("板块接口返回空数据")
            industry_df = _normalize_industry_df(board_raw)
            logs.append(("info", f"✅ 行业板块数据获取成功 ({used_board_api})"))
            break
        except Exception as e:
            last_board_err = e
            if attempt < 2:
                time.sleep(0.5)
    if industry_df is None:
        logs.append(("warning", f"获取行业板块数据失败: {last_board_err}"))

    return index_data, industry_df, logs


@st.cache_data(ttl=120, show_spinner=False)
def get_stock_fund_data(symbol: str):
    """
    获取个股近期资金流向数据（适配 AKShare >= 1.20.45 + 120s 缓存）
    返回: (DataFrame | None, error_msg | None)
    """
    market = _infer_market(symbol)
    last_error = None

    for attempt in range(3):
        try:
            fund_data_history, _ = _call_ak_compat(
                ["stock_fund_flow_individual_hist_em", "stock_individual_fund_flow"],
                stock=symbol,
                market=market,
            )
            if fund_data_history is None or fund_data_history.empty:
                return None, "无法获取资金流历史数据（接口返回为空）。"

            df = fund_data_history.copy()
            date_col = next(
                (c for c in ("日期", "date", "时间") if c in df.columns),
                None,
            )
            if date_col:
                df[date_col] = pd.to_datetime(df[date_col])
                df.sort_values(date_col, ascending=True, inplace=True)
                df[date_col] = df[date_col].dt.strftime("%Y-%m-%d")
                df.set_index(date_col, inplace=True)

            return df.tail(5), None
        except Exception as e:
            last_error = e
            if attempt < 2:
                time.sleep(1)

    return (
        None,
        f"获取失败（接口 stock_fund_flow_individual_hist_em，market={market}）: {last_error}",
    )


def get_current_market_phase() -> str:
    """判断当前属于短线的哪个交易周期"""
    current_time = datetime.now().time()
    if current_time < datetime.strptime("11:00", "%H:%M").time():
        return "早盘 (开盘-11:00) —— 情绪定调与试错期"
    elif current_time < datetime.strptime("14:00", "%H:%M").time():
        return "午盘 (11:00-14:00) —— 分歧检验与承接期"
    else:
        return "收盘/尾盘 (14:00-收盘) —— 资金沉淀与次日预期博弈期"


def _render_logs(logs):
    """在 UI 层统一输出数据抓取日志"""
    for level, msg in logs:
        if level == "info":
            st.info(msg)
        elif level == "warning":
            st.warning(msg)
        elif level == "error":
            st.error(msg)


# ----------------- II. 智能分析模块 -----------------

def _call_gemini(prompt: str, temperature: float = 0.7) -> str:
    """统一封装 Gemini 调用与异常处理"""
    if client is None:
        return "⚠️ 未配置有效的 `GEMINI_API_KEY`，请在 `.streamlit/secrets.toml` 或部署环境中配置。"
    try:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
            config={"temperature": temperature},
        )
        return response.text or "模型未返回有效文本。"
    except Exception as e:
        return f"❌ Gemini API 调用失败: {e}"


def generate_sector_scan(industry_df, market_phase: str) -> str:
    if industry_df is None or industry_df.empty:
        return "数据获取失败，无法生成报告。"

    industry_str = industry_df.to_string(index=False)
    prompt = f"""
    你是一位顶尖的 A 股短线量化交易员，深谙资金情绪、打板接力与板块轮动规律。
    当前盘面处于：【{market_phase}】

    以下是最新实时板块涨幅榜 Top 15 的数据（包含涨跌幅与换手率）：
    {industry_str}

    请根据当前**特定的交易时段**，生成一份《板块短线狙击与机会扫描报告》。
    要求：
1. **时段定性分析**：
  - 如果是早盘：分析赚钱效应在哪，是否有主线逼空，提示追涨风险或首板试错方向。
  - 如果是午盘：分析早盘强势板块是否出现筹码松动，哪些低位板块有资金做高低切承接。
  - 如果是尾盘/收盘：分析资金在沉淀哪些板块博弈次日溢价，总结全天情绪周期（退潮/混沌/主升）。
2. **量价与换手洞察**：结合换手率和涨幅，指出哪个板块是“真金白银”的攻击，哪个是缩量诱多。
3. **短线操作纪律**：给出明确的“关注方向”和“规避雷区”。
4. **格式：** 使用 Markdown，充满交易实战感，观点一针见血。
    """
    with st.spinner(f"🧠 Gemini 正在进行【{market_phase.split(' ')[0]}】短线机会扫描..."):
        return _call_gemini(prompt, temperature=0.8)


def generate_market_analysis(industry_df) -> str:
    if industry_df is None or industry_df.empty:
        return "数据获取异常，无法生成报告。"

    industry_str = industry_df.to_string(index=False)
    prompt = f"""
    你是一位经验丰富的 A 股市场首席策略分析师。以下是今日 A 股行业板块涨幅 Top 15：
    {industry_str}

    请生成一份《今日大盘宏观分析与明日预测》，要求：
1. **大盘定调：** 总结今日市场是情绪主导还是价值主导，资金流向何处。
2. **核心主线：** 分析涨幅榜前排行业，确定市场主线。
3. **明日预测：** 给出对明日走势的定性预测（看多/看空/震荡），并说明策略建议。
4. **格式：** Markdown 格式，分段清晰。
    """
    with st.spinner("🧠 Gemini 正在生成大盘宏观分析..."):
        return _call_gemini(prompt, temperature=0.7)


def generate_stock_analysis(symbol: str, fund_data) -> str:
    if fund_data is None or fund_data.empty:
        return "数据获取失败，无法生成报告。"

    fund_str = fund_data.to_string()
    prompt = f"""
    你是一位顶尖的 A 股量化交易员，擅长识破主力资金的对倒与洗盘动作。
    以下是代码 {symbol} 最近 5 个交易日的主力资金流数据：
    {fund_str}

    请生成一份《个股主力资金意图穿透报告》。要求：
1. **主力意图：** 定性分析资金近 5 日是在“吸筹”、“震荡洗盘”还是“派发/出货”。
2. **交易建议：** 给出基于资金流的明确短期交易动作。
3. **格式：** Markdown 格式。
    """
    with st.spinner(f"🧠 Gemini 正在穿透 {symbol} 主力资金意图..."):
        return _call_gemini(prompt, temperature=0.7)


# ----------------- III. Streamlit UI 界面 -----------------

def plot_index_kline(df: pd.DataFrame):
    """绘制极简指数走势图"""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df.index, df["收盘"], label="上证指数收盘价", color="#d62728", linewidth=2)
    ax.set_title("近90日上证指数走势 (趋势跟踪)", fontdict={"fontsize": 14, "fontweight": "bold"})
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)


def main_app():
    st.title("⚡ AI 自动化 A 股短线量化中枢")

    st.sidebar.header("🕹️ 战术指挥中心")
    analysis_type = st.sidebar.radio(
        "选择火力侦察模块",
        ("一、大盘宏观分析", "二、板块短线盘中扫描", "三、个股资金穿透"),
        index=1,
    )
    if st.sidebar.button("🔄 强制刷新行情缓存"):
        st.cache_data.clear()
        st.sidebar.success("缓存已清空")

    if analysis_type == "一、大盘宏观分析":
        st.header("📈 大盘走势与宏观热点")
        if st.button("🚀 启动宏观扫描"):
            with st.spinner("📡 正在获取大盘与行业板块数据..."):
                index_data, industry_df, logs = get_market_summary_data()
            _render_logs(logs)
            if index_data is not None:
                plot_index_kline(index_data)
            if industry_df is not None:
                st.dataframe(industry_df.head(10), use_container_width=True)
                st.markdown(generate_market_analysis(industry_df))

    elif analysis_type == "二、板块短线盘中扫描":
        st.header("🎯 板块每日机会扫描 (动态时段)")
        phase = get_current_market_phase()
        st.info(f"⏱️ **当前盘面时区判定：** {phase}")

        if st.button("🔥 提取当前时段爆点机会"):
            with st.spinner("📡 正在获取实时行业板块数据..."):
                _, industry_df, logs = get_market_summary_data()
            _render_logs(logs)
            if industry_df is not None:
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.subheader("实时异动板块前排")
                    st.dataframe(industry_df, use_container_width=True)
                with col2:
                    st.subheader("🤖 交易员 AI 决断")
                    st.markdown(generate_sector_scan(industry_df, phase))
            else:
                st.error("盘口数据抓取失败。")

    elif analysis_type == "三、个股资金穿透":
        st.header("🔍 个股资金流与主力底牌分析")
        stock_symbol = st.text_input("输入 6 位股票代码狙击 (如 000001)", value="600519").strip()
        if st.button("🕵️‍♀️ 穿透主力资金"):
            if len(stock_symbol) == 6 and stock_symbol.isdigit():
                with st.spinner(f"📡 正在获取 {stock_symbol} 的主力资金流向..."):
                    fund_data, error_msg = get_stock_fund_data(stock_symbol)
                if not error_msg:
                    st.dataframe(fund_data, use_container_width=True)
                    st.markdown(generate_stock_analysis(stock_symbol, fund_data))
                else:
                    st.error(error_msg)
            else:
                st.warning("请检查代码格式，仅支持 6 位纯数字。")


if __name__ == "__main__":
    main_app()
