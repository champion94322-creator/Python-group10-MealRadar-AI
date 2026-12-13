"""MealRadar AI — Streamlit 主程式。執行：streamlit run app.py"""
from __future__ import annotations

import csv
import hmac
import os
import time as _time
import uuid
from datetime import date, datetime, time

import pandas as pd
import streamlit as st

import generate_data
from core import (CATEGORY_LABELS, CONFIRM_REPORTERS, CROWD_LABELS, DATA_DIR, REPORT_COOLDOWN, REPORT_MAX_AGE,
                  STALE_MINUTES, STOCK_LABELS, STORE_TYPE_LABELS, WEATHER_LABELS, WEIGHTS, Query, SellOutPredictor,
                  add_report, append_inventory, current_listing, load_all, parse_query, recommend)
import trial_app
from access import PasscodeGuard, client_ip, is_local_request
from trial import DIET_OPTIONS, check_image, parse_diet
from vision import backend_name, match_item, recognize

st.set_page_config(page_title="MealRadar AI", page_icon="🍱", layout="wide")

SCENARIOS = {
    "情境 A：週一 12:00 下課尖峰（晴天）": (datetime(2026, 12, 7, 12, 0), "sunny"),
    "情境 B：週一 12:00 下課尖峰（雨天）": (datetime(2026, 12, 7, 12, 0), "rainy"),
    "情境 C：週一 19:30 接近打烊（晴天）": (datetime(2026, 12, 7, 19, 30), "sunny"),
}
CUSTOM = "自訂時間與天氣"
CATEGORY_OPTIONS = [None, *CATEGORY_LABELS]
VISION_LOG = DATA_DIR / "vision_eval_log.csv"
REFRESH_SECONDS = 10
STOCK_ICONS = {"plenty": "🟢", "low": "🟡", "sold_out": "🔴"}
CROWD_ICONS = {"none": "🟢", "short": "🟡", "medium": "🟠", "long": "🔴"}

# 匿名代號：只用來避免同一人短時間重複回報，不連結任何個資
st.session_state.setdefault("sid", uuid.uuid4().hex[:8])


# ---------------------------------------------------------------------------
# 通行碼：透過公開網址（ngrok 通道）連進來時需要；在筆電上直接用 localhost 打開不用
# ---------------------------------------------------------------------------

def _is_local() -> bool:
    return is_local_request(st.context.headers)


@st.cache_resource
def _guard() -> PasscodeGuard:
    """全站共用一個計數器（所有連線共享），猜錯太多次就暫時鎖住。"""
    return PasscodeGuard()


PASSCODE = os.getenv("MEALRADAR_PASSCODE", "")  # 寫在 .env，vision 匯入時已讀入
if PASSCODE and not _is_local() and not st.session_state.get("authed"):
    st.title("🍱 MealRadar AI")
    ip = client_ip(st.context.headers)
    with st.form("passcode"):
        code = st.text_input("請輸入通行碼", type="password")
        if st.form_submit_button("進入", type="primary"):
            wait = _guard().wait_seconds(ip, _time.time())
            if wait:
                st.error(f"嘗試太多次，請 {wait // 60 + 1} 分鐘後再試")
            elif hmac.compare_digest(code.strip(), PASSCODE):
                _guard().success(ip)
                st.session_state.authed = True
                st.rerun()
            else:
                _guard().failure(ip, _time.time())
                st.error("通行碼不對")
    st.stop()


# ---------------------------------------------------------------------------
# 第一次使用：飲食問卷。答案存在網址的 ?diet=...，加到手機主畫面後下次自動套用，伺服器不存
# ---------------------------------------------------------------------------

if "diet" not in st.query_params:
    st.title("🍱 歡迎使用 MealRadar")
    st.markdown("先花 10 秒告訴我們你的飲食習慣，推薦時會自動避開不能吃的餐點。")
    with st.form("diet_form"):
        c1, c2 = st.columns(2)
        nopork = c1.checkbox("不吃豬")
        nobeef = c2.checkbox("不吃牛")
        veg = st.radio("飲食類型", ["葷食", "蛋奶素", "全素"], horizontal=True)
        nospicy = st.checkbox("不吃辣")
        st.caption("答案只存在這個網頁的網址裡，不會上傳或記錄到伺服器。把網頁加到手機主畫面，下次就不用再填。")
        if st.form_submit_button("開始使用", type="primary"):
            picked = [k for k, on in [("nopork", nopork), ("nobeef", nobeef), ("nospicy", nospicy)] if on]
            picked += {"蛋奶素": ["lacto"], "全素": ["vegan"]}.get(veg, [])
            st.query_params["diet"] = ",".join(picked) or "none"
            st.rerun()
    st.stop()

DIET = parse_diet(st.query_params.get("diet"))

MODES = ["📍 實測模式（真實店家）", "🎬 示範模式（虛構店家）"]
with st.sidebar:
    st.title("🍱 MealRadar AI")
    st.caption("現在哪裡不用等、還有沒有得吃")
    if _is_local():
        mode = st.radio("模式", MODES, key="mode")
    else:
        # 示範模式會改寫報告用的示範資料，只開放在筆電上操作；公開網址只提供實測模式
        mode = MODES[0]
    st.caption("飲食限制：" + ("、".join(DIET_OPTIONS[x] for x in sorted(DIET)) or "無"))
    if st.button("重新填寫飲食問卷"):
        del st.query_params["diet"]
        st.rerun()
    st.toggle(f"即時更新（每 {REFRESH_SECONDS} 秒）", value=True, key="live",
              help="自動重新讀取其他人的回報；Demo 時開著，就能看到別支手機的回報出現")
    st.caption(f"你的匿名代號：{st.session_state.sid}")
    if not PASSCODE and not _is_local():
        st.warning("尚未設定通行碼，拿到網址的人都能使用")
    st.divider()

if mode == MODES[0]:
    trial_app.render(st.session_state.sid, DIET, st.session_state.get("live", True), local=_is_local())
    st.stop()


# ---------------------------------------------------------------------------
# 資料載入（依檔案修改時間快取）
# ---------------------------------------------------------------------------

def _mtimes() -> tuple:
    return tuple(p.stat().st_mtime if p.exists() else 0 for p in sorted(DATA_DIR.glob("*.csv")))


@st.cache_data(show_spinner="讀取資料中…")
def get_dataset(mtimes: tuple):  # 參數名不可加底線，否則 Streamlit 不會拿它當快取鍵
    return load_all()


@st.cache_resource(show_spinner="建立售完預測模型中…")
def get_predictor(sales_mtime: float, _sales: pd.DataFrame) -> SellOutPredictor:
    return SellOutPredictor(_sales)


def load():
    ds = get_dataset(_mtimes())
    sales_path = DATA_DIR / "sales_history.csv"
    predictor = get_predictor(sales_path.stat().st_mtime if sales_path.exists() else 0, ds.sales)
    return ds, predictor


# ---------------------------------------------------------------------------
# 顯示用小工具
# ---------------------------------------------------------------------------

def fmt_price(r) -> str:
    if pd.notna(r["discount_price"]):
        return f"{int(r['discount_price'])} 元（原 {int(r['price'])}）"
    return f"{int(r['price'])} 元"


def fmt_eta(eta) -> str:
    return "打烊前不會售完" if pd.isna(eta) else f"預計 {eta:%H:%M} 售完"


def fmt_age(r) -> str:
    text = f"店家 {int(r['age_min'])} 分鐘前"
    if r["stale"]:
        return f"⚠️ {text}，資料可能不準"
    if r["fresh_age"] < r["age_min"]:
        text += f"・顧客 {int(r['fresh_age'])} 分鐘前"
    return text


def fmt_report(r) -> str:
    status = r["report_status"]
    if status is None or pd.isna(status):
        return "—"
    label = "可能已售完" if status == "sold_out" and r["report_count"] < CONFIRM_REPORTERS else STOCK_LABELS[status]
    return f"{STOCK_ICONS[status]} {label}（{int(r['report_count'])} 人・{int(r['report_age'])} 分鐘前）"


def fmt_crowd(r) -> str:
    if pd.isna(r["wait_min"]):
        return "尚無回報"
    who = f"（{int(r['crowd_count'])} 人回報）"
    if r["queue_people"] < 0.5:
        return "不用排" + who
    return f"約 {r['queue_people']:.0f} 人・等 {r['wait_min']:.0f} 分" + who


def result_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "排名": range(1, len(df) + 1),
        "店家": df["store_name"],
        "餐點": df["item_name"],
        "類型": df["category"].map(CATEGORY_LABELS),
        "價格": df.apply(fmt_price, axis=1),
        "剩餘份數": df["quantity"],
        "售完預測": df["eta"].map(fmt_eta),
        "顧客回報": df.apply(fmt_report, axis=1),
        "步行": df["walk_minutes"].map(lambda m: f"{m} 分鐘"),
        "排隊": df.apply(fmt_crowd, axis=1),
        "資料更新": df.apply(fmt_age, axis=1),
        "推薦分數": df["score"],
    })


# ---------------------------------------------------------------------------
# 側邊欄：情境
# ---------------------------------------------------------------------------

ds, predictor = load()

with st.sidebar:
    choice = st.radio("用餐情境", [*SCENARIOS, CUSTOM])
    if choice == CUSTOM:
        d = st.date_input("日期", date(2026, 12, 7))
        t = st.time_input("時間", time(12, 0), step=600)
        weather = st.selectbox("天氣", list(WEATHER_LABELS), format_func=WEATHER_LABELS.get)
        now = datetime.combine(d, t)
    else:
        now, weather = SCENARIOS[choice]
    st.info(f"🕒 {now:%Y-%m-%d}（{'一二三四五六日'[now.weekday()]}）{now:%H:%M}　{WEATHER_LABELS[weather]}")

    st.caption(f"拍照辨識：{backend_name()}")
    if st.button("重設示範資料", help="重新產生 data/ 底下的 CSV，清除店家頁的更新紀錄"):
        generate_data.main()
        VISION_LOG.unlink(missing_ok=True)
        st.cache_data.clear()
        st.cache_resource.clear()
        st.session_state.pop("vision", None)
        st.rerun()

st.warning("⚠️ 本頁所有店家、餐點與數字皆為**虛構店家／模擬資料**，並非中央大學校內店家的實際資料。"
           "售完時間為預測值，不保證到場仍有餐點。", icon="📢")

if ds.errors:
    with st.expander(f"資料檢查發現 {len(ds.errors)} 個問題（有問題的資料列已略過）", expanded=False):
        for e in ds.errors:
            st.write("•", e)

listing = current_listing(ds, predictor, now, weather)


def live(fn):
    """包成 Streamlit fragment：開啟即時更新時，每 REFRESH_SECONDS 秒只重跑這一塊，不必整頁重新整理。"""
    return st.fragment(run_every=REFRESH_SECONDS if st.session_state.get("live", True) else None)(fn)


def fresh_listing() -> pd.DataFrame:
    d, p = load()
    return current_listing(d, p, now, weather)


tab_find, tab_report, tab_store, tab_sale, tab_compare = st.tabs(
    ["🔍 找餐", "📣 我要回報", "🏪 店家更新", "🏷️ 剩食出清", "📊 情境比較"])

# ---------------------------------------------------------------------------
# 找餐頁
# ---------------------------------------------------------------------------

st.session_state.setdefault("q_budget", 100)
st.session_state.setdefault("q_category", None)
st.session_state.setdefault("q_walk", 10)

with tab_find:
    st.subheader("用一句話找餐")
    c1, c2 = st.columns([4, 1])
    text = c1.text_input("想吃什麼？", placeholder="例如：80 元內想吃飯，5 分鐘內走得到",
                         label_visibility="collapsed")
    if c2.button("解析條件", width="stretch", type="primary") and text.strip():
        q = parse_query(text, Query(st.session_state.q_budget, None, st.session_state.q_walk))
        st.session_state.q_budget = max(30, min(200, q.budget))
        st.session_state.q_category = q.category
        st.session_state.q_walk = max(1, min(15, q.max_walk))
        st.caption(f"已解析（關鍵字規則）：預算 {q.budget} 元、"
                   f"類型 {CATEGORY_LABELS.get(q.category, '不限')}、步行 {q.max_walk} 分鐘內")

    c1, c2, c3 = st.columns(3)
    c1.slider("預算（元）", 30, 200, step=5, key="q_budget")
    c2.selectbox("想吃的類型", CATEGORY_OPTIONS, key="q_category",
                 format_func=lambda c: "不限" if c is None else CATEGORY_LABELS[c])
    c3.slider("可接受步行時間（分鐘）", 1, 15, key="q_walk")
    query = Query(st.session_state.q_budget, st.session_state.q_category, st.session_state.q_walk)

    @live
    def find_results(query: Query) -> None:
        lst = fresh_listing()
        ranked, excluded = recommend(lst, query, now) if not lst.empty else (pd.DataFrame(), pd.DataFrame())

        if ranked.empty:
            st.error("目前沒有符合條件、且抵達時仍有餘量的餐點。可以放寬預算或步行時間試試。")
        else:
            top = ranked.iloc[0]
            st.success(f"**首選：{top['store_name']}的{top['item_name']}**　{fmt_price(top)}・"
                       f"剩 {top['quantity']} 份・{fmt_eta(top['eta'])}・步行 {top['walk_minutes']} 分鐘")
            st.dataframe(result_table(ranked), hide_index=True, width="stretch")
            with st.expander("推薦分數怎麼算？"):
                w = WEIGHTS
                st.markdown(f"推薦分數 = {w['availability']} × 餘量充足度 + {w['price']} × 價格 + {w['distance']} × 距離"
                            f" + {w['wait']} × 排隊等待 + {w['freshness']} × 資料新鮮度")
                st.markdown(f"- **餘量充足度**以「走過去＋排隊後拿到餐點的時間」和預計售完時間比較\n"
                            f"- **顧客回報**「快沒了」或只有 1 人說賣完：售完預測提前到 15 分鐘內；"
                            f"{CONFIRM_REPORTERS} 人以上回報賣完：不推薦\n"
                            f"- **排隊等待**＝回報的排隊人數 × 該類店家每位客人結帳時間；沒有回報時給 80 分\n"
                            f"- **資料新鮮度**取店家更新與顧客回報中較新的一筆；超過 {STALE_MINUTES} 分鐘標示「資料可能不準」\n"
                            f"- 顧客回報 {REPORT_MAX_AGE} 分鐘後失效，越舊權重越低；店家重新更新後，以店家資料為準")
                st.dataframe(ranked[["store_name", "item_name", "fit_availability", "fit_price", "fit_distance",
                                     "fit_wait", "fit_freshness", "score"]].rename(columns={
                    "store_name": "店家", "item_name": "餐點", "fit_availability": "餘量充足度",
                    "fit_price": "價格", "fit_distance": "距離", "fit_wait": "排隊等待", "fit_freshness": "資料新鮮度",
                    "score": "總分"}),
                    hide_index=True, width="stretch")

        if not excluded.empty:
            with st.expander(f"未推薦的餐點（{len(excluded)} 項）與原因"):
                st.dataframe(pd.DataFrame({"店家": excluded["store_name"], "餐點": excluded["item_name"],
                                           "原因": excluded["reason"]}), hide_index=True, width="stretch")

    find_results(query)

# ---------------------------------------------------------------------------
# 顧客回報頁
# ---------------------------------------------------------------------------

with tab_report:
    st.subheader("📣 我要回報：幫其他同學看一下現場")
    st.caption(f"不用登入，也不蒐集個資；同一項目 {REPORT_COOLDOWN} 分鐘內只能回報一次。"
               f"回報時間記為目前情境時間 {now:%H:%M}，{REPORT_MAX_AGE} 分鐘後失效。")
    if msg := st.session_state.pop("report_msg", None):
        (st.success if msg[0] else st.warning)(msg[1])

    def send(store_id: str, item_id: str, kind: str, value: str) -> None:
        st.session_state.report_msg = add_report(st.session_state.sid, store_id, item_id, kind, value, now)
        st.rerun()

    r_names = dict(zip(ds.stores["store_id"], ds.stores["store_name"]))
    r_store = st.selectbox("你在哪一家店？", list(r_names), format_func=lambda s_: r_names[s_], key="r_store")

    st.markdown("**現在排隊狀況**")
    for col, (value, label) in zip(st.columns(len(CROWD_LABELS)), CROWD_LABELS.items()):
        if col.button(f"{CROWD_ICONS[value]} {label}", key=f"crowd_{value}", width="stretch"):
            send(r_store, "", "crowd", value)

    r_items = ds.menu[ds.menu["store_id"] == r_store]
    r_item_names = dict(zip(r_items["item_id"], r_items["item_name"]))
    r_item = st.selectbox("哪一項餐點？", list(r_item_names), format_func=lambda i_: r_item_names[i_], key="r_item")
    st.markdown("**這項餐點還有嗎？**")
    for col, (value, label) in zip(st.columns(len(STOCK_LABELS)), STOCK_LABELS.items()):
        if col.button(f"{STOCK_ICONS[value]} {label}", key=f"stock_{value}", width="stretch"):
            send(r_store, r_item, "stock", value)

    @live
    def report_feed() -> None:
        d, _ = load()
        rep_ = d.reports
        if not rep_.empty:
            age = (now - pd.to_datetime(rep_["reported_at"])).dt.total_seconds() / 60
            rep_ = rep_[(age >= 0) & (age <= REPORT_MAX_AGE)].sort_values("reported_at", ascending=False)
        st.markdown(f"**最近 {REPORT_MAX_AGE} 分鐘的回報**")
        if rep_.empty:
            st.info("還沒有人回報，當第一個吧！")
            return
        names = dict(zip(d.menu["item_id"], d.menu["item_name"]))
        st.dataframe(pd.DataFrame({
            "時間": rep_["reported_at"].dt.strftime("%H:%M"),
            "店家": rep_["store_id"].map(dict(zip(d.stores["store_id"], d.stores["store_name"]))),
            "項目": rep_["item_id"].map(names).fillna("排隊人潮"),
            "回報": [f"{STOCK_ICONS[v]} {STOCK_LABELS[v]}" if k == "stock" else f"{CROWD_ICONS[v]} {CROWD_LABELS[v]}"
                     for k, v in zip(rep_["kind"], rep_["value"])],
            "是你": (rep_["session_id"] == st.session_state.sid).map({True: "✔", False: ""}),
        }).head(20), hide_index=True, width="stretch")

    report_feed()

# ---------------------------------------------------------------------------
# 店家頁
# ---------------------------------------------------------------------------

with tab_store:
    st.subheader("店家更新庫存（模擬帳號）")
    store_names = dict(zip(ds.stores["store_id"], ds.stores["store_name"]))
    store_id = st.selectbox("店家", list(store_names), format_func=lambda s: f"{store_names[s]}（{s}）")
    items = ds.menu[ds.menu["store_id"] == store_id].copy()
    cur = listing.set_index("item_id") if not listing.empty else pd.DataFrame(columns=["quantity", "discount_price"])
    items["current"] = items["item_id"].map(cur["quantity"]).fillna(0).astype(int)
    items["current_discount"] = items["item_id"].map(cur["discount_price"])
    st.caption(f"更新時間會記為目前情境時間 {now:%H:%M}。重新發布後，先前的顧客餘量回報就以你的資料為準。")

    @live
    def store_alerts(sid_: str) -> None:
        lst = fresh_listing()
        if lst.empty:
            return
        mine = lst[(lst["store_id"] == sid_) & lst["report_status"].isin(["low", "sold_out"])]
        crowd = lst[lst["store_id"] == sid_].head(1)
        if not mine.empty:
            st.warning("**顧客回報**：" + "、".join(f"{r['item_name']} {fmt_report(r)}" for _, r in mine.iterrows())
                       + "。建議拍照或手動確認一次。")
        if not crowd.empty and pd.notna(crowd.iloc[0]["wait_min"]):
            st.info(f"**顧客回報的排隊人潮**：{fmt_crowd(crowd.iloc[0])}")

    store_alerts(store_id)

    mode = st.radio("更新方式", ["📷 拍照辨識", "✍️ 手動更新"], horizontal=True)
    sale = st.checkbox("全部套用 7 折出清（接近打烊時使用）")

    def editor_frame(ai_counts: dict[str, int] | None) -> pd.DataFrame:
        df = pd.DataFrame({
            "item_id": items["item_id"],
            "品名": items["item_name"],
            "原價": items["price"],
            "目前份數": items["current"],
        })
        if ai_counts is not None:
            df["AI 辨識份數"] = items["item_name"].map(ai_counts).astype("Int64")
            df["確認份數"] = df["AI 辨識份數"].fillna(df["目前份數"]).astype(int)
        else:
            df["確認份數"] = df["目前份數"]
        disc = (items["price"] * 0.7).round().astype("Int64") if sale else items["current_discount"]
        df["出清價（空白＝不打折）"] = pd.Series(disc.values, index=df.index).astype("Int64")
        return df

    def publish(edited: pd.DataFrame, source: str) -> None:
        rows = [{"item_id": r["item_id"], "quantity": int(r["確認份數"]), "updated_at": now, "source": source,
                 "discount_price": r["出清價（空白＝不打折）"]} for _, r in edited.iterrows()]
        append_inventory(rows)
        if source == "photo_ai":
            new = not VISION_LOG.exists()
            with VISION_LOG.open("a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["logged_at", "item_id", "ai_count", "confirmed_count"])
                for _, r in edited.iterrows():
                    ai = r["AI 辨識份數"]
                    w.writerow([f"{now:%Y-%m-%d %H:%M}", r["item_id"], "" if pd.isna(ai) else int(ai),
                                int(r["確認份數"])])
        st.session_state.pop("vision", None)
        st.cache_data.clear()
        st.session_state["published"] = f"已發布 {len(rows)} 項餐點的庫存（{now:%H:%M}）。"
        st.rerun()

    if msg := st.session_state.pop("published", None):
        st.success(msg)

    columns = {"item_id": None,
               "確認份數": st.column_config.NumberColumn(min_value=0, step=1, required=True),
               "出清價（空白＝不打折）": st.column_config.NumberColumn(min_value=0, step=1)}
    locked = ["品名", "原價", "目前份數", "AI 辨識份數"]

    if mode.startswith("📷"):
        photo = st.file_uploader("上傳餐檯照片（只拍餐點，不拍人臉）", type=["jpg", "jpeg", "png"])
        photo_problem = check_image(photo.getvalue()) if photo else None
        if photo_problem:
            st.warning(photo_problem)
        if photo and not photo_problem and st.button("AI 辨識", type="primary"):
            with st.spinner("辨識中…"):
                result, how = recognize(photo.getvalue(), photo.type, dict(zip(items["item_name"], items["current"])))
            matched, unknown = {}, []
            for x in result:
                name = match_item(x["item_name"], list(items["item_name"]))
                if name:
                    matched[name] = x["count"]
                else:
                    unknown.append(x["item_name"])
            st.session_state.vision = {"store_id": store_id, "how": how, "counts": matched, "unknown": unknown}

        v = st.session_state.get("vision")
        if v and v["store_id"] == store_id:
            if photo and not photo_problem:
                st.image(photo, width=320)
            st.info(f"辨識來源：{v['how']}。請逐項確認或修正份數，**按下「確認發布」前不會寫入資料**。")
            if v["unknown"]:
                st.warning("以下辨識結果對應不到菜單，已略過：" + "、".join(v["unknown"]))
            edited = st.data_editor(editor_frame(v["counts"]), column_config=columns, disabled=locked,
                                    hide_index=True, width="stretch", key=f"ed_ai_{store_id}_{sale}")
            if st.button("確認發布", type="primary"):
                publish(edited, "photo_ai")
    else:
        edited = st.data_editor(editor_frame(None), column_config=columns, disabled=locked,
                                hide_index=True, width="stretch", key=f"ed_manual_{store_id}_{sale}")
        if st.button("確認發布", type="primary"):
            publish(edited, "manual")

    if VISION_LOG.exists():
        log = pd.read_csv(VISION_LOG).dropna(subset=["ai_count"])
        if not log.empty:
            mae = (log["ai_count"] - log["confirmed_count"]).abs().mean()
            st.caption(f"拍照辨識準確度紀錄：共 {len(log)} 筆，AI 份數與店員確認份數平均差 {mae:.2f} 份。")

# ---------------------------------------------------------------------------
# 出清頁
# ---------------------------------------------------------------------------

with tab_sale:
    st.subheader("剩食出清專區")
    if listing.empty:
        sale_items = listing
    else:
        sale_items = listing[listing["discount_price"].notna() & (listing["quantity"] > 0)
                             & (listing["close_at"] > now) & ~listing["customer_sold_out"]]
    if sale_items.empty:
        st.info("目前沒有出清中的餐點。可切換到「情境 C：接近打烊」，或在店家頁設定出清價。")
    else:
        cols = st.columns(3)
        for i, (_, r) in enumerate(sale_items.iterrows()):
            off = 100 - round(r["discount_price"] / r["price"] * 100)
            with cols[i % 3].container(border=True):
                st.markdown(f"**{r['item_name']}**　🏷️ 省 {off}%")
                st.markdown(f"{r['store_name']}・步行 {r['walk_minutes']} 分鐘")
                st.markdown(f"~~{r['price']} 元~~ → **{r['discount_price']} 元**・剩 {r['quantity']} 份")
                st.caption(f"{r['close_time']:%H:%M} 打烊・{fmt_eta(r['eta'])}・排隊 {fmt_crowd(r)}")
                if fmt_report(r) != "—":
                    st.caption(f"顧客回報：{fmt_report(r)}")
        st.caption("出清餐點品質由店家依原本食安規範負責，平台不代為保證。")

# ---------------------------------------------------------------------------
# 情境比較頁
# ---------------------------------------------------------------------------

with tab_compare:
    st.subheader("同樣的條件，在不同情境下的推薦")
    st.caption(f"使用找餐頁目前的條件：預算 {query.budget} 元、類型 {CATEGORY_LABELS.get(query.category, '不限')}、"
               f"步行 {query.max_walk} 分鐘內")
    results = {}
    cols = st.columns(len(SCENARIOS))
    for col, (name, (t_, w_)) in zip(cols, SCENARIOS.items()):
        lst = current_listing(ds, predictor, t_, w_)
        r_, _ = recommend(lst, query, t_) if not lst.empty else (pd.DataFrame(), None)
        results[name] = lst
        with col:
            st.markdown(f"**{name.split('：')[0]}**　{name.split('：')[1]}")
            if r_.empty:
                st.write("沒有符合條件的餐點")
            else:
                st.dataframe(pd.DataFrame({"店家": r_["store_name"], "餐點": r_["item_name"],
                                           "售完預測": r_["eta"].map(lambda e: "—" if pd.isna(e) else f"{e:%H:%M}"),
                                           "分數": r_["score"]}).head(5),
                             hide_index=True, width="stretch")

    st.markdown("**晴天 vs 雨天：午餐預計售完時間**")
    a, b = (results[k] for k in list(SCENARIOS)[:2])
    if not a.empty:
        cmp = a[["item_id", "store_name", "item_name", "walk_minutes", "quantity", "eta"]].merge(
            b[["item_id", "eta"]], on="item_id", suffixes=("_a", "_b"))
        st.dataframe(pd.DataFrame({
            "店家": cmp["store_name"], "餐點": cmp["item_name"], "步行（分）": cmp["walk_minutes"],
            "剩餘": cmp["quantity"],
            "晴天售完": cmp["eta_a"].map(lambda e: "打烊前不會" if pd.isna(e) else f"{e:%H:%M}"),
            "雨天售完": cmp["eta_b"].map(lambda e: "打烊前不會" if pd.isna(e) else f"{e:%H:%M}"),
        }), hide_index=True, width="stretch")
        st.caption("模擬資料設定：雨天時步行 4 分鐘內的店家銷售變快、較遠的店家變慢。")

    with st.expander("店家資料"):
        st.dataframe(ds.stores.assign(store_type=ds.stores["store_type"].map(STORE_TYPE_LABELS)).rename(columns={
            "store_id": "代碼", "store_name": "店名（虛構）", "store_type": "類型", "location": "位置",
            "walk_minutes": "步行（分）", "open_time": "營業開始", "close_time": "營業結束"}),
            hide_index=True, width="stretch")
