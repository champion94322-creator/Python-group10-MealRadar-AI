"""測試中的新功能的 Streamlit 畫面（實測模式側欄「🧪 測試中的新功能」打開才顯示）。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import future as F
import trial as T


# ---------------------------------------------------------------------------
# 1. 總用餐時長＋ 2. 人潮預測：放在首頁
# ---------------------------------------------------------------------------

def pick_building() -> str | None:
    walk = F.load_walk()
    options = ["（不算走路時間）", *F.buildings(walk)]
    b = st.selectbox("🧪 你現在在哪棟大樓？選了就改用「總用餐時長」排序", options, key="f_building")
    if b == options[0]:
        return None
    st.caption(f"總用餐時長＝走路＋排隊＋等餐。{F.walk_source_text(walk, b)}；等餐時間也是推估。")
    return b


def apply_total_time(ov: pd.DataFrame, building: str | None, now) -> pd.DataFrame:
    if not building:
        return ov
    return F.total_time(ov, F.load_walk(), building, now)


def card_extras(d: T.TrialData, r: pd.Series, now) -> None:
    lines = []
    if "total_min" in r and pd.notna(r.get("total_min")):
        lines.append(f"🚶 走路 {r['walk_min']:.0f} ＋ ⏱️ 排隊 {r['wait_min']:.0f} ＋ 🍳 等餐 {r['prep_min']:.0f} "
                     f"＝ **約 {r['total_min']:.0f} 分鐘**，{r['ready_at']:%H:%M} 左右拿到餐")
    store = d.stores[d.stores["store_id"] == r["store_id"]].iloc[0]
    fc = F.forecast(d, store, now)
    parts = []
    for f in fc:
        if f["basis"] == "closed":
            parts.append(f"{f['minutes']} 分後已打烊")
        elif f["wait_min"] is None:
            parts.append(f"{f['minutes']} 分後 無資料")
        else:
            icon = F.trend_icon(r["wait_min"], f["wait_min"])
            parts.append(f"{f['minutes']} 分後 約 {f['wait_min']:.0f} 分鐘 {icon}")
    if parts:
        lines.append("🔮 預測：" + "　".join(parts))
    for line in lines:
        st.markdown(line)
    if parts:
        st.caption("預測＝歷史推估逐時段往後推，再用現場回報修正；資料還少，僅供參考")


# ---------------------------------------------------------------------------
# 3. 店家數據後台
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="產生模擬資料中…")
def _simulated_cached(stores_csv: str, baseline_csv: str, calendar_csv: str) -> pd.DataFrame:
    from io import StringIO
    stores = pd.read_csv(StringIO(stores_csv), dtype=str, keep_default_na=False)
    baseline = pd.read_csv(StringIO(baseline_csv), dtype=str, keep_default_na=False)
    calendar = pd.read_csv(StringIO(calendar_csv), dtype=str, keep_default_na=False)
    for c in ("start", "end"):
        calendar[c] = pd.to_datetime(calendar[c]).dt.date
    d = T.TrialData(stores, pd.DataFrame(), baseline, pd.DataFrame(), pd.DataFrame())
    return F.simulate_history(d, calendar)


def _simulated(data: T.TrialData, calendar: pd.DataFrame) -> pd.DataFrame:
    """模擬資料只跟店家、推估與行事曆有關，用 CSV 文字當快取鍵，資料改了就重算。"""
    return _simulated_cached(data.stores.to_csv(index=False), data.baseline.to_csv(index=False),
                             calendar.to_csv(index=False))


def dashboard_tab(data: T.TrialData) -> None:
    st.subheader("📈 店家數據後台（測試版）")
    st.caption("分析不同學期階段的人潮，協助店家備料。真正有用需要累積好幾個學期的回報資料。")
    calendar = F.load_calendar()
    if calendar.empty:
        st.warning("找不到學期行事曆（data/trial/calendar.csv）。")
        return
    st.caption("學期階段依 data/trial/calendar.csv（日期為暫定，待依學校行事曆確認）；週末一律算「假日」。")

    c1, c2 = st.columns([3, 2])
    names = dict(zip(data.stores["store_id"], data.stores["store_name"]))
    store_id = c1.selectbox("店家", list(names), format_func=names.get, key="f_dash_store")
    use_sim = c2.toggle("使用模擬歷史資料", value=True, key="f_dash_sim",
                        help="目前真實回報太少，打開後用模擬資料展示畫面")

    if use_sim:
        reports = _simulated(data, calendar)
        st.warning("⚠️ 目前顯示的是**模擬資料**：各階段人潮倍率是我們假設的，只用來展示後台畫面，不代表真實情況。",
                   icon="⚠️")
    else:
        reports = data.reports

    by_period = F.crowd_by_period(reports, calendar, store_id)
    if by_period.empty:
        st.info("這家店還沒有排隊回報。實測累積資料後，這裡就會出現統計。")
        return
    days = int(by_period["days"].sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("排隊回報筆數", f"{int(by_period['reports'].sum())}")
    m2.metric("涵蓋天數", f"{days}")
    m3.metric("涵蓋學期階段", f"{len(by_period)}")
    if days < F.MIN_DAYS:
        st.info(f"資料只涵蓋 {days} 天（少於 {F.MIN_DAYS} 天），下面的統計只供參考。")

    st.markdown("**各學期階段的平均排隊人數**")
    import altair as alt
    chart = alt.Chart(by_period).mark_bar().encode(
        x=alt.X("avg_people:Q", title="平均排隊人數"),
        y=alt.Y("period:N", title=None, sort=list(by_period["period"])),
        tooltip=[alt.Tooltip("period:N", title="階段"), alt.Tooltip("avg_people:Q", title="平均人數", format=".1f"),
                 alt.Tooltip("days:Q", title="天數")])
    st.altair_chart(chart, width="stretch")

    st.markdown("**各時段 × 學期階段（平均排隊人數）**")
    st.dataframe(F.crowd_by_slot(reports, calendar, store_id).rename_axis("時段"), width="stretch")

    tips = F.prep_advice(by_period)
    st.markdown("**備料建議**")
    if tips:
        for t in tips:
            st.write("•", t)
    else:
        st.write("各階段人潮差不多，維持平常的備料量即可。")
    st.caption("下一步：搭配店家訪談，確認店家真正需要哪些數據、多久看一次。")


# ---------------------------------------------------------------------------
# 4. 回報等級與頭貼
# ---------------------------------------------------------------------------

def avatar(sid: str) -> str:
    return st.session_state.get("f_avatar", "🙂")


def level_section(sid: str, reports: pd.DataFrame) -> None:
    count = F.report_count(reports, sid)
    lv = F.level_of(count)
    with st.container(border=True):
        c1, c2 = st.columns([1, 4])
        img = st.session_state.get("f_avatar_img")
        if img and lv["upload"]:
            c1.image(img, width=64)
        else:
            c1.markdown(f"<div style='font-size:48px'>{avatar(sid)}</div>", unsafe_allow_html=True)
        c2.markdown(f"**🧪 {lv['name']}**　已回報 {count} 次")
        c2.progress(lv["progress"], text=(f"再回報 {lv['to_next']} 次升到 {lv['next_name']}" if lv["next_name"]
                                          else "已經是最高等級"))
        current = st.session_state.get("f_avatar", "🙂")
        if current not in lv["avatars"]:
            current = "🙂"
        st.session_state.f_avatar = st.radio("選擇頭貼", lv["avatars"], index=lv["avatars"].index(current),
                                             horizontal=True, key="f_avatar_pick")
        if lv["upload"]:
            up = st.file_uploader("最高等級：上傳自己的頭貼", type=["jpg", "jpeg", "png"], key="f_avatar_up")
            if up:
                st.session_state.f_avatar_img = up.getvalue()
        else:
            st.caption("升到 Lv4 就能上傳自己的頭貼。")
        st.caption("⚠️ 目前沒有登入系統，等級只在這次開啟網頁期間有效；上傳的頭貼只存在你的瀏覽階段，不會存到伺服器。"
                   "正式版需要登入系統與資安防護，才能保存等級。")
