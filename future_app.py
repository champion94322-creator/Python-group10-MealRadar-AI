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
    st.caption(f"總用餐時長＝走路＋排隊＋等餐。{F.walk_source_text(walk, b)}；等餐時間也是推估。"
               "每家店都有「🗺️ Google 地圖」連結，可以對照 Google 估的步行時間。")
    return b


def road_banner(now) -> None:
    status = F.road_now(now)
    if not status:
        st.caption("🚦 路況：最近 30 分鐘沒有人回報，平常這個時段也不塞")
        return
    st.caption("🚦 路況：" + "　".join(
        f"{F.ROAD_SEGMENTS[k]} {F.ROAD_ICONS[v['value']]} {F.ROAD_LABELS[v['value']]}"
        + ("（模擬推估：平常這時段）" if v.get("simulated") else f"（{v['count']} 人・{v['age']} 分前）")
        for k, v in status.items()))


def apply_total_time(ov: pd.DataFrame, building: str | None, now) -> pd.DataFrame:
    if not building:
        return ov
    out = F.total_time(ov, F.load_walk(), building, now, F.road_now(now),
                       F.prep_status(F.load_prep(), now))
    out["maps_url"] = [F.maps_walk_url(building, r) for _, r in out.iterrows()]
    return out


def card_extras(d: T.TrialData, r: pd.Series, now) -> None:
    lines = []
    if "total_min" in r and pd.notna(r.get("total_min")):
        road = f"（路況 ×{r['walk_factor']:.2f}）" if r["walk_factor"] != 1 else ""
        n = int(r.get("prep_count", 0) or 0)
        prep_src = f"（{n} 人回報）" if n else "（推估）"
        lines.append(f"🚶 走路 {r['walk_min']:.0f}{road} ＋ ⏱️ 排隊 {r['wait_min']:.0f} ＋ 🍳 等餐 {r['prep_min']:.0f}{prep_src} "
                     f"＝ **約 {r['total_min']:.0f} 分鐘**，{r['ready_at']:%H:%M} 左右拿到餐")
    if "maps_url" in r and r.get("maps_url"):
        lines.append(f"[🗺️ 在 Google 地圖看步行路線]({r['maps_url']})")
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

def road_report_section(sid: str, now) -> None:
    """路況回報：走過來的路上順不順。"""
    with st.container(border=True):
        st.markdown("**🚦 路況和天氣：走過來的路上順不順？**")
        if msg := st.session_state.pop("f_road_msg", None):
            (st.success if msg[0] else st.warning)(msg[1])
        seg = st.radio("哪一段路", list(F.ROAD_SEGMENTS), format_func=F.ROAD_SEGMENTS.get, horizontal=True,
                       key="f_road_seg")
        for col, (v, label) in zip(st.columns(len(F.ROAD_LABELS)), F.ROAD_LABELS.items()):
            if col.button(f"{F.ROAD_ICONS[v]} {label}", key=f"f_road_{v}", width="stretch"):
                st.session_state.f_road_msg = F.add_road_report(sid, seg, v, now)
                st.rerun()
        st.caption("路況會調整「總用餐時長」裡的走路時間（人多 ×1.15、很擠 ×1.3、下雨 ×1.2，皆為推估）。")


def prep_report_section(sid: str, store_id: str, store_name: str, now) -> None:
    """等餐回報：拿到餐的同學回報點完餐等了幾分鐘。"""
    if msg := st.session_state.pop("f_prep_msg", None):
        (st.success if msg[0] else st.warning)(msg[1])
    st.markdown(f"**🍳 拿到餐了嗎？在{store_name}點完餐等了幾分鐘？**")
    for col, (m, label) in zip(st.columns(len(F.PREP_CHOICES)), F.PREP_CHOICES.items()):
        if col.button(label, key=f"f_prep_{m}", width="stretch"):
            st.session_state.f_prep_msg = F.add_prep_report(sid, store_id, m, now)
            st.rerun()
    st.caption("只算「點完餐到拿到餐」，不含排隊。回報越多，「總用餐時長」裡的等餐時間越接近實際。")


def avatar(sid: str, reports: pd.DataFrame | None = None) -> str:
    """回報列表裡顯示的等級徽章。"""
    if reports is None:
        return "✔"
    return F.tier_of(F.accuracy_stats(reports, sid))["badge"]


def level_section(sid: str, reports: pd.DataFrame) -> None:
    stats = F.accuracy_stats(reports, sid)
    tier = F.tier_of(stats)
    with st.container(border=True):
        character = st.session_state.get("f_char", "onigiri")
        if character not in tier["characters"]:
            character = "onigiri"
        frame = min(st.session_state.get("f_frame", tier["index"]), tier["index"])
        c1, c2 = st.columns([1, 4])
        c1.markdown(F.avatar_svg(character, frame), unsafe_allow_html=True)   # 固定的 SVG，不含使用者輸入
        acc = "還沒有可比對的回報" if stats["accuracy"] is None else \
            f"{stats['accuracy']:.0%}（{stats['matched']}/{stats['checked']} 次和別人相符）"
        c2.markdown(f"**🧪 {tier['badge']} {tier['name']}**　回報 {stats['count']} 次・準確率 {acc}")
        c2.caption(tier["next_hint"] or "已經是最高等級 💎")

        if tier["index"] == 0:
            st.caption("新手只能使用預設的白飯糰。每升一級解鎖更高級的食物：便當 → 豪華拉麵 → 鐵板牛排 → 金箔握壽司。")
        else:
            a, b = st.columns(2)
            st.session_state.f_char = a.selectbox("頭貼角色", tier["characters"], format_func=F.CHARACTERS.get,
                                                  index=tier["characters"].index(character), key="f_char_pick")
            st.session_state.f_frame = b.selectbox("外框", list(range(tier["index"] + 1)),
                                                   format_func=lambda i: tier["frame_names"][i],
                                                   index=frame, key="f_frame_pick")
        with st.expander("等級怎麼算？"):
            st.markdown("\n".join(
                f"- {b} **{n}**：回報 {c} 次" + (f"，至少 {k} 次能和別人比對、準確率 {a:.0%} 以上" if a else "")
                for n, b, c, k, a, _, _ in F.TIERS))
            st.caption(f"準確率：你回報的前後 {F.MATCH_WINDOW} 分鐘內，有別人回報同一家店的同一個項目，"
                       "就拿來比對；答案相同或只差一級算相符。沒人可以比對的回報不算對也不算錯。")
        st.caption("⚠️ 目前沒有登入系統，等級只在這次開啟網頁期間有效。正式版需要登入系統與資安防護，才能保存等級。")
