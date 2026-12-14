"""實測模式的 Streamlit 畫面：現在哪裡不用等、我要回報（含照片辨識）、找吃的、資料怎麼來。"""
from __future__ import annotations

import time as _time

import pandas as pd
import streamlit as st

import future as F
import future_app as FA
import trial as T
from vision import analyze_crowd, analyze_shelf, backend_name

REFRESH_SECONDS = 10


TIME_LIMITS = ["10 分", "15 分", "20 分", "30 分", "45 分", "60 分", "不限"]


def _fmt_wait(r) -> str:
    if r["wait_min"] is None or pd.isna(r["wait_min"]):
        return "⏱️ 尚無資料"
    if r["wait_min"] < 1:
        return "⏱️ 幾乎不用等"
    return f"⏱️ 約 {r['wait_min']:.0f} 分鐘（約 {r['people']:.0f} 人排隊）"


def _fmt_level(state: dict | None, labels: dict, icons: dict) -> str:
    rep = state["report"] if state else None
    if not rep:
        return "⚪ 沒有回報"
    label = labels[rep["status"]]
    if rep["status"] in ("empty", "sold_out") and rep["count"] < T.CONFIRM_REPORTERS:
        label = "可能" + label
    return f"{icons[rep['status']]} {label}（{rep['count']} 人・{rep['age']} 分前）"


def _crowd_level(people: float) -> str:
    if people < 1:
        return "none"
    if people <= 5:
        return "short"
    if people <= 10:
        return "medium"
    return "long"


def render(sid: str, diet: set[str], live_on: bool, local: bool = False) -> None:
    """local＝在筆電上直接打開。示範時間會寫入報告用的示範檔，只開放給筆電，避免透過公開網址被弄亂。"""
    live = st.fragment(run_every=REFRESH_SECONDS if live_on else None)

    with st.sidebar:
        demo_time = False
        if local:
            demo_time = st.toggle(f"使用示範時間（{T.DEMO_NOW:%m/%d} 週一 {T.DEMO_NOW:%H:%M}）", key="trial_demo",
                                  help="報告時中午已過，可切到這裡展示午餐尖峰的畫面；回報會寫進另一個示範檔，不影響實測資料。"
                                       "只有在筆電上打開才看得到這個開關")
            if demo_time and st.button("重設示範資料", help="清掉示範時間裡新送出的回報，恢復成原本的示範內容"):
                T.write_demo_reports()
                st.rerun()
        st.caption(f"拍照辨識：{backend_name()}")
        future_on = st.toggle("🧪 測試中的新功能", value=False, key="future_on",
                              help="總用餐時長、10／20 分鐘後人潮預測、店家數據後台、回報等級與頭貼。尚未實測，數字多為推估")

    reports_file = "demo_reports.csv" if demo_time else "reports.csv"

    def now_():
        return T.DEMO_NOW if demo_time else T.taipei_now()

    def data_():
        return T.load_trial(reports_file)

    T.purge_photos(_time.time())
    data = data_()
    now = now_()

    st.info(f"📍 **實測模式**：中央大學校內與後門的真實店家。"
            f"{'目前使用**示範時間與示範回報**。' if demo_time else ''}"
            "菜單與價格取自網路公開資料，可能過時；沒人回報時的人潮為推估，實際情況請親自確認。", icon="📍")
    if data.errors:
        with st.expander(f"資料檢查發現 {len(data.errors)} 個問題"):
            for e in data.errors:
                st.write("•", e)

    tab_names = ["⏱️ 現在哪裡不用等", "📣 我要回報", "🍱 找吃的", "ℹ️ 資料怎麼來"]
    if future_on:
        tab_names.append("📈 店家後台（測試版）")
    tab_home, tab_report, tab_food, tab_info, *tab_more = st.tabs(tab_names)

    # -----------------------------------------------------------------------
    with tab_home:
        building = FA.pick_building() if future_on else None

        @live
        def overview() -> None:
            d, n = data_(), now_()
            ov = T.store_overview(d, n, diet)
            if future_on:
                FA.road_banner(n)
                ov = FA.apply_total_time(ov, building, n)
            st.subheader(f"現在哪裡不用等　🕒 {n:%m/%d}（{T.WEEKDAY_LABELS[n.weekday()]}）{n:%H:%M}")
            if diet:
                st.caption("已套用飲食限制：" + "、".join(T.DIET_OPTIONS[x] for x in sorted(diet))
                           + "（依菜單標註，請再向店家確認）")
            open_ = ov[ov["status"] == "open"]
            no_fit = open_[(open_["store_type"] != "convenience") & (open_["item_count"] > 0)
                           & (open_["edible_count"] == 0)]
            fit = open_.drop(no_fit.index)
            if fit.empty:
                st.warning("現在沒有符合條件、而且有開的店家。")
            for _, r in fit.iterrows():
                _store_card(d, r, n, diet, future_on)
            if not no_fit.empty:
                with st.expander(f"有開，但依菜單沒有你能吃的（{len(no_fit)} 家）"):
                    for _, r in no_fit.iterrows():
                        st.write(f"• {r['store_name']}　{_fmt_wait(r)}")
            closed = ov[ov["status"] != "open"]
            if not closed.empty:
                st.markdown("**現在沒開**")
                st.caption("　".join(f"{r['store_name']}：{r['status_text']}" for _, r in closed.iterrows()))

        overview()

    # -----------------------------------------------------------------------
    with tab_report:
        st.info("📷 要上傳**人潮或貨架照片**：先在下面選店家，再滑到最下面的「拍照讓 AI 判斷」。")
        FA.level_section(sid, data.reports)   # 回報等級與頭貼：不用打開 🧪 也看得到
        FA.road_report_section(sid, now)   # 路況、下雨：不用打開 🧪 也能回報
        _report_tab(sid, data, now, reports_file, demo_time, live, data_, now_, future_on)

    # -----------------------------------------------------------------------
    with tab_food:
        st.subheader("🍱 找吃的")
        c1, c2 = st.columns(2)
        budget = c1.slider("預算（元）", 50, 400, 200, step=10, key="t_budget")
        only_open = c2.toggle("只看現在有開的", value=True, key="t_open")
        c3, c4 = st.columns(2)
        buildings = F.buildings(F.load_walk())
        building = c3.selectbox("你現在在哪？", buildings, key="t_food_building")
        limit = c4.select_slider("最多有幾分鐘吃飯（走路＋排隊＋等餐）", TIME_LIMITS, value="不限", key="t_time")
        ov = FA.apply_total_time(T.store_overview(data, now, diet), building, now).set_index("store_id")
        max_min = None if limit == "不限" else int(limit.split()[0])
        FA.road_banner(now)
        rows = []
        for _, it in data.menu.iterrows():
            ok, why = T.edible(it, diet)
            s = ov.loc[it["store_id"]]
            if not ok or (only_open and s["status"] != "open"):
                continue
            price = int(it["price"]) if it["price"] else None
            if price is not None and price > budget:
                continue
            total = s.get("total_min")
            has_total = total is not None and not pd.isna(total)
            if max_min is not None and has_total and total > max_min:
                continue
            state = s["states"].get(it["item_id"])
            rows.append({
                "店家": s["store_name"], "餐點": it["item_name"],
                "價格": f"{price} 元" if price else "價格待確認",
                "總時長": (f"約 {total:.0f} 分（{s['ready_at']:%H:%M} 拿到）" if has_total
                         else "無法估計"),
                "等待": _fmt_wait(s).replace("⏱️ ", "") if s["status"] == "open" else s["status_text"],
                "現場回報": _fmt_level(state, T.STOCK_LABELS, T.STOCK_ICONS) if state else "—",
                "備註": "、".join(x for x in [why, it["note"]] if x),
                "_w": total if has_total else 999,
            })
        # 便利商店沒有逐項菜單：每個貨架列一列，價格用常見價格帶
        for sid_, s in ov.iterrows():
            if s["store_type"] != "convenience" or (only_open and s["status"] != "open"):
                continue
            total = s.get("total_min")
            has_total = total is not None and not pd.isna(total)
            if max_min is not None and has_total and total > max_min:
                continue
            for k, name in T.SHELVES.items():
                lo, hi = T.SHELF_PRICES[k]
                if lo > budget:
                    continue
                state = s["states"].get(k)
                rows.append({
                    "店家": s["store_name"], "餐點": f"{name}（貨架）",
                    "價格": f"約 {lo}–{hi} 元",
                    "總時長": (f"約 {total:.0f} 分（{s['ready_at']:%H:%M} 拿到）" if has_total else "無法估計"),
                    "等待": _fmt_wait(s).replace("⏱️ ", "") if s["status"] == "open" else s["status_text"],
                    "現場回報": _fmt_level(state, T.SHELF_LABELS, T.SHELF_ICONS) if state else "⚪ 沒有回報",
                    "備註": "品項多，飲食限制請看包裝標示" if diet else "",
                    "_w": total if has_total else 999,
                })
        if not rows:
            st.info("沒有符合條件的餐點。可以調高預算、放寬時間，或關掉「只看現在有開的」。")
        else:
            df = pd.DataFrame(rows).sort_values(["_w", "店家"]).drop(columns="_w")
            st.dataframe(df, hide_index=True, width="stretch")
            st.caption("依總時長排序：總時長＝走路＋排隊＋點完餐等餐（有同學回報就用回報，沒有就用推估）。"
                       "「無法估計」的店不會被時間條件過濾掉。便利商店品項太多，以貨架分類列出，價格是常見價格帶。")

    # -----------------------------------------------------------------------
    with tab_info:
        st.subheader("ℹ️ 資料怎麼來")
        st.markdown(f"""
- **等候時間**＝排隊人數 × 每位客人大約要等的分鐘數（便利商店 0.5、自助餐 1、早午餐 1.5、餐廳 2，皆為推估）
- **排隊人數的來源**，依序採用：
  1. 👥 **顧客回報**：{T.REPORT_MAX_AGE} 分鐘內有效，每 {T.REPORT_HALF_LIFE} 分鐘權重減半；同一人同一項目 {T.REPORT_COOLDOWN} 分鐘內只算一次
  2. 📊 **歷史推估**：Google 地圖熱門時段與我們的經驗推估，每 30 分鐘一格
- **貨架與熱門餐點**：{T.CONFIRM_REPORTERS} 人以上回報「空了／賣完了」才算確定，只有 1 人時顯示「可能空了」
- **通常幾點賣完**：至少 2 天有人回報賣完，就用回報時間的中位數；否則用經驗推估。接近這個時間 {T.NEAR_SELLOUT_MIN} 分鐘內會提醒
- **照片**：送出前自動模糊人臉，並去除定位資訊；{T.PHOTO_MAX_AGE} 分鐘後自動刪除，只在店家詳細資料裡顯示
- **照片辨識用量**：每人每 {T.SESSION_PHOTO_COOLDOWN} 分鐘 1 張，全站每天 {T.DAILY_PHOTO_LIMIT} 張
""")
        src = data.baseline.groupby("source").size()
        st.caption("目前的人潮推估資料：" + "、".join(f"{T.SOURCE_TEXT.get(k, k)} {v} 格" for k, v in src.items())
                   + "。要更新請編輯 data/trial/baseline.csv 的 level 與 source 欄位。")

    if future_on:
        with tab_more[0]:
            FA.dashboard_tab(data)


def _store_card(d: T.TrialData, r: pd.Series, now, diet: set[str], future_on: bool = False) -> None:
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        c1.markdown(f"**{r['store_name']}**　{T.STORE_TYPE_LABELS[r['store_type']]}・{r['area']}")
        c2.markdown(f"**{_fmt_wait(r)}**")
        st.caption(f"{r['source_text']}　·　{r['status_text']}")
        if r["store_type"] == "convenience":
            st.markdown("　".join(f"{name} {_fmt_level(r['states'].get(k), T.SHELF_LABELS, T.SHELF_ICONS)}"
                                 for k, name in T.SHELVES.items()))
        else:
            names = dict(zip(d.menu["item_id"], d.menu["item_name"]))
            parts = [f"{names[k]} {_fmt_level(v, T.STOCK_LABELS, T.STOCK_ICONS)}" for k, v in r["states"].items()
                     if v["report"]]
            if parts:
                st.markdown("　".join(parts))
            if diet:
                st.caption(f"依你的飲食限制，可吃 {r['edible_count']} / {r['item_count']} 項")
        for a in r["sellout_alerts"]:
            st.warning(f"{a}，現在去可能選擇不多", icon="⏰")
        if future_on:
            FA.card_extras(d, r, now)

        with st.expander(f"📋 {r['store_name']} 詳細資料"):
            s = d.stores.set_index("store_id").loc[r["store_id"]]
            st.write(f"📍 {s['location']}" + (f"　📝 {s['note']}" if s["note"] else ""))
            st.caption("營業時間：" + "　".join(f"週{T.WEEKDAY_LABELS[i]} {s[w] or '公休'}"
                                           for i, w in enumerate(T.WEEKDAYS)))
            items = d.menu[d.menu["store_id"] == r["store_id"]]
            if not items.empty:
                rows = []
                for _, it in items.iterrows():
                    ok, why = T.edible(it, diet)
                    if ok:
                        rows.append({"餐點": it["item_name"], "價格": f"{it['price']} 元" if it["price"] else "待確認",
                                     "備註": "、".join(x for x in [why, it["note"]] if x)})
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                hidden = len(items) - len(rows)
                if hidden:
                    st.caption(f"另有 {hidden} 項不符合你的飲食限制，已隱藏。")
            usual = [(k, v["usual"]) for k, v in r["states"].items() if v["usual"]]
            if usual:
                names = {**T.SHELVES, **dict(zip(d.menu["item_id"], d.menu["item_name"]))}
                st.caption("通常賣完時間：" + "　".join(
                    f"{names.get(k, k)} {u[0]:%H:%M}（{T.SOURCE_TEXT.get(u[1], u[1])}）" for k, u in usual))
            photos = d.reports[(d.reports["store_id"] == r["store_id"]) & (d.reports["photo"] != "")]
            photos = [p for p in photos.sort_values("reported_at", ascending=False)["photo"]
                      if (T.PHOTO_DIR / p).exists()]
            if photos:
                st.caption(f"最近 {T.PHOTO_MAX_AGE} 分鐘的現場照片（人臉已模糊）")
                st.image([str(T.PHOTO_DIR / p) for p in photos[:3]], width=220)


def _report_tab(sid, data, now, reports_file, demo_time, live, data_, now_, future_on=False) -> None:
    st.subheader("📣 我要回報：幫其他同學看一下現場")
    st.caption(f"不用登入；同一項目 {T.REPORT_COOLDOWN} 分鐘內只算一次，{T.REPORT_MAX_AGE} 分鐘後失效。"
               + ("（示範時間：回報寫進示範檔）" if demo_time else ""))
    if msg := st.session_state.pop("t_msg", None):
        (st.success if msg[0] else st.warning)(msg[1])

    def send(store_id, target, kind, value, people=None, photo=""):
        st.session_state.t_msg = T.add_report(sid, store_id, target, kind, value, now, people, photo, reports_file)
        st.rerun()

    ov = T.store_overview(data, now, set())
    names = dict(zip(ov["store_id"], ov["store_name"]))
    status = dict(zip(ov["store_id"], ov["status_text"]))
    store_id = st.selectbox("你在哪一家店？", list(names), key="t_store",
                            format_func=lambda s: f"{names[s]}（{status[s]}）")
    store = data.stores.set_index("store_id").loc[store_id]
    is_cvs = store["store_type"] == "convenience"

    st.markdown("**現在排隊狀況**")
    for col, (v, label) in zip(st.columns(4), T.CROWD_LABELS.items()):
        if col.button(f"{T.CROWD_ICONS[v]} {label}", key=f"t_crowd_{v}", width="stretch"):
            send(store_id, "", "crowd", v)

    if is_cvs:
        st.markdown("**鮮食櫃還剩多少？**")
        for k, name in T.SHELVES.items():
            cols = st.columns([2, 2, 2, 2])
            cols[0].markdown(f"{name}")
            for col, (v, label) in zip(cols[1:], T.SHELF_LABELS.items()):
                if col.button(f"{T.SHELF_ICONS[v]} {label}", key=f"t_shelf_{k}_{v}", width="stretch"):
                    send(store_id, k, "shelf", v)
    else:
        items = data.menu[data.menu["store_id"] == store_id].sort_values("popular", ascending=False)
        if not items.empty:
            inames = dict(zip(items["item_id"], items["item_name"]))
            item = st.selectbox("哪一項餐點？", list(inames), format_func=inames.get, key=f"t_item_{store_id}")
            for col, (v, label) in zip(st.columns(3), T.STOCK_LABELS.items()):
                if col.button(f"{T.STOCK_ICONS[v]} {label}", key=f"t_stock_{v}", width="stretch"):
                    send(store_id, item, "stock", v)

    if not is_cvs:
        FA.prep_report_section(sid, store_id, names[store_id], now)

    st.divider()
    st.markdown("**📷 拍照讓 AI 判斷**")
    st.caption(f"照片會先模糊人臉、去除定位資訊，{T.PHOTO_MAX_AGE} 分鐘後自動刪除。請盡量從背後或遠處拍，不要拍到別人的正臉。")
    st.caption("📸 拍清楚才準：排隊要拍到**點餐櫃台和整條隊伍**；隔著玻璃容易反光、看不到店內。"
               "門口沒人排但**內用座位坐滿**時，AI 可能算成不用等，請改用上面的按鈕回報。")
    kinds = ["排隊人潮", "鮮食櫃"] if is_cvs else ["排隊人潮"]
    kind = st.radio("要拍什麼？", kinds, horizontal=True, key="t_photo_kind")
    photo = st.file_uploader("上傳或拍一張照片", type=["jpg", "jpeg", "png"], key=f"t_photo_{store_id}")
    if photo and st.button("AI 分析", type="primary"):
        last = st.session_state.get("t_last_photo", 0)
        wait = T.SESSION_PHOTO_COOLDOWN * 60 - (_time.time() - last)
        if wait > 0:
            st.warning(f"每 {T.SESSION_PHOTO_COOLDOWN} 分鐘只能辨識 1 張，請再等 {wait / 60:.0f} 分鐘，或先用上面的按鈕回報。")
        elif (prepared := T.prepare_photo(photo.getvalue()))[2] is not None:
            st.warning(prepared[2])   # 照片不合格或模糊失敗：不送 AI、不扣額度
        elif not T.use_quota(now.date()):
            st.warning(f"今天全站的照片辨識額度（{T.DAILY_PHOTO_LIMIT} 張）已用完，請用上面的按鈕回報。")
        else:
            st.session_state.t_last_photo = _time.time()
            jpeg, faces, _ = prepared   # 只有模糊後的照片會送出
            with st.spinner("AI 分析中…"):
                if kind == "排隊人潮":
                    result, how = analyze_crowd(jpeg, "image/jpeg")
                else:
                    result, how = analyze_shelf(jpeg, "image/jpeg", T.SHELVES)
            st.session_state.t_photo = {"store_id": store_id, "kind": kind, "result": result, "how": how,
                                        "jpeg": jpeg, "faces": faces}

    res = st.session_state.get("t_photo")
    if res and res["store_id"] == store_id:
        st.image(res["jpeg"], width=260, caption=f"模糊後的照片（偵測到 {res['faces']} 張臉）")
        st.info(f"辨識來源：{res['how']}。{res['result'].get('note', '')}　請確認或修改後再送出。")
        if res["kind"] == "排隊人潮":
            people = st.number_input("排隊人數", 0, 60, int(res["result"]["people"]), key="t_people")
            if st.button("確認送出", type="primary"):
                name = T.save_photo(res["jpeg"])
                st.session_state.pop("t_photo")
                send(store_id, "", "crowd", _crowd_level(people), people, name)
        else:
            choices = ["skip", *T.SHELF_LABELS]
            picked = {}
            for k, name in T.SHELVES.items():
                default = res["result"]["shelves"].get(k, "skip")
                picked[k] = st.selectbox(name, choices, index=choices.index(default), key=f"t_sh_{k}",
                                         format_func=lambda v: "不回報" if v == "skip" else T.SHELF_LABELS[v])
            if st.button("確認送出", type="primary"):
                name = T.save_photo(res["jpeg"])
                msgs = [T.add_report(sid, store_id, k, "shelf", v, now, None, name, reports_file)
                        for k, v in picked.items() if v != "skip"]
                st.session_state.pop("t_photo")
                ok = sum(m[0] for m in msgs)
                st.session_state.t_msg = (ok > 0, f"已送出 {ok} 項貨架回報" + ("" if ok == len(msgs) else
                                          f"，{len(msgs) - ok} 項 {T.REPORT_COOLDOWN} 分鐘內回報過，略過"))
                st.rerun()

    @live
    def feed() -> None:
        d, n = data_(), now_()
        rep = d.reports
        if not rep.empty:
            age = (n - rep["reported_at"]).dt.total_seconds() / 60
            rep = rep[(age >= 0) & (age <= T.REPORT_MAX_AGE)].sort_values("reported_at", ascending=False)
        st.markdown(f"**最近 {T.REPORT_MAX_AGE} 分鐘的回報**")
        if rep.empty:
            st.info("還沒有人回報，當第一個吧！")
            return
        snames = dict(zip(d.stores["store_id"], d.stores["store_name"]))
        inames = {**T.SHELVES, **dict(zip(d.menu["item_id"], d.menu["item_name"]))}

        def what(r):
            if r["kind"] == "crowd":
                extra = f"（照片 {int(r['people'])} 人）" if pd.notna(r["people"]) else ""
                return f"{T.CROWD_ICONS[r['value']]} {T.CROWD_LABELS[r['value']]}{extra}"
            labels, icons = ((T.SHELF_LABELS, T.SHELF_ICONS) if r["kind"] == "shelf"
                             else (T.STOCK_LABELS, T.STOCK_ICONS))
            return f"{icons[r['value']]} {labels[r['value']]}"

        st.dataframe(pd.DataFrame({
            "時間": rep["reported_at"].dt.strftime("%H:%M"),
            "店家": rep["store_id"].map(snames),
            "項目": [inames.get(t, "排隊人潮") if t else "排隊人潮" for t in rep["target"]],
            "回報": [what(r) for _, r in rep.iterrows()],
            "是你": (rep["session_id"] == sid).map({True: FA.avatar(sid, d.reports), False: ""}),
        }).head(20), hide_index=True, width="stretch")

    feed()
