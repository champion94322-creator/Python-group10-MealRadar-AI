"""拍照辨識。

後端優先順序：OpenRouter → Azure OpenAI → 示範模式（模擬結果，畫面會明確標示）。

- recognize()       店家拍餐檯，辨識各品項份數（示範模式的店家頁使用）
- analyze_crowd()   顧客拍排隊人潮，估算人數（實測模式）
- analyze_shelf()   顧客拍便利商店貨架，估算各類別多寡（實測模式）

環境變數寫在專案根目錄的 .env（已列入 .gitignore，不會上傳）：
    OPENROUTER_API_KEY、OPENROUTER_MODEL（選填，預設 google/gemini-2.5-flash-lite）
    或 AZURE_OPENAI_ENDPOINT、AZURE_OPENAI_API_KEY、AZURE_OPENAI_DEPLOYMENT
"""
from __future__ import annotations

import base64
import difflib
import hashlib
import json
import os
import random
import re
from pathlib import Path

OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "google/gemini-2.5-flash-lite"


def _load_dotenv(path: Path = Path(__file__).parent / ".env") -> None:
    """讀取專案根目錄的 .env（簡易版，不覆蓋已存在的環境變數）。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

PROMPT = (
    "你是校園餐廳的庫存助理。請辨識照片中餐檯或冷藏櫃上的餐點品項與份數。"
    "可能的品名有：{names}。"
    '只回傳 JSON 物件，格式為 {{"items": [{{"item_name": "排骨便當", "count": 8}}]}}，'
    "看不清楚的品項不要列出。"
)
CROWD_PROMPT = (
    "你在幫大學生判斷餐廳或便利商店現在要排多久。請數照片中正在排隊、等候點餐或等結帳的人數，"
    "店員與路過的人不算。只回傳 JSON：{\"people\": 整數, \"note\": \"一句話說明\"}。看不清楚就盡量估計。"
)
SHELF_PROMPT = (
    "你在幫大學生判斷便利商店鮮食櫃還剩多少。照片中可能有這些類別：{cats}。"
    "每個類別判斷 plenty（還很多）、few（剩幾個）、empty（空了）；照片裡看不到的類別填 unknown。"
    "只回傳 JSON：{{\"shelves\": {{\"bento\": \"few\", ...}}, \"note\": \"一句話說明\"}}。"
)


def openrouter_configured() -> bool:
    return bool(os.getenv("OPENROUTER_API_KEY"))


def azure_configured() -> bool:
    return all(os.getenv(k) for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"))


def backend_name() -> str:
    if openrouter_configured():
        return f"OpenRouter（{os.getenv('OPENROUTER_MODEL') or DEFAULT_MODEL}）"
    if azure_configured():
        return "Azure OpenAI"
    return "示範模式"


def match_item(name: str, menu_names: list[str]) -> str | None:
    """用字串相似度把 AI 回傳的品名對應到菜單品名。"""
    if name in menu_names:
        return name
    hits = difflib.get_close_matches(name, menu_names, n=1, cutoff=0.4)
    return hits[0] if hits else None


def parse_json(text: str) -> dict:
    """模型有時會在 JSON 外面加說明或 ```json 區塊，取出第一個 {...}。"""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError(f"模型沒有回傳 JSON：{(text or '')[:80]!r}")
    return json.loads(m.group(0))


def _ask_vision(system: str, image_bytes: bytes, mime: str) -> dict:
    """把照片送給看圖模型，回傳解析後的 JSON。"""
    from openai import AzureOpenAI, OpenAI

    if openrouter_configured():
        client = OpenAI(base_url=OPENROUTER_URL, api_key=os.environ["OPENROUTER_API_KEY"], timeout=30)
        model = os.getenv("OPENROUTER_MODEL") or DEFAULT_MODEL
    else:
        client = AzureOpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"],
                             azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                             api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"), timeout=30)
        model = os.environ["AZURE_OPENAI_DEPLOYMENT"]
    b64 = base64.b64encode(image_bytes).decode()
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "text", "text": "請分析這張照片，只回傳 JSON。"},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ]},
        ],
    )
    return parse_json(resp.choices[0].message.content)


def _ai_ready() -> bool:
    return openrouter_configured() or azure_configured()


# ---------------------------------------------------------------------------
# 店家拍餐檯（示範模式店家頁）
# ---------------------------------------------------------------------------

def _recognize_demo(image_bytes: bytes, current_qty: dict[str, int]) -> list[dict]:
    """示範模式：以照片內容雜湊當亂數種子，在目前庫存附近產生可重現的模擬數量。"""
    rng = random.Random(hashlib.sha256(image_bytes).hexdigest())
    return [{"item_name": name, "count": max(0, qty + rng.randint(-2, 1))} for name, qty in current_qty.items()]


def recognize(image_bytes: bytes, mime: str, current_qty: dict[str, int]) -> tuple[list[dict], str]:
    """回傳 (辨識結果, 模式說明)。current_qty 是 {菜單品名: 目前份數}。"""
    if _ai_ready():
        try:
            data = _ask_vision(PROMPT.format(names="、".join(current_qty)), image_bytes, mime)
            items = [{"item_name": str(x["item_name"]), "count": max(0, int(x["count"]))}
                     for x in data.get("items", [])]
            return items, backend_name()
        except Exception as e:  # noqa: BLE001 — Demo 不能中斷，失敗就退回示範模式
            return _recognize_demo(image_bytes, current_qty), f"示範模式（AI 呼叫失敗：{e}）"
    return _recognize_demo(image_bytes, current_qty), "示範模式（未設定金鑰，結果為模擬）"


# ---------------------------------------------------------------------------
# 顧客拍人潮與貨架（實測模式）
# ---------------------------------------------------------------------------

def analyze_crowd(image_bytes: bytes, mime: str) -> tuple[dict, str]:
    """回傳 ({"people": int, "note": str}, 模式說明)。"""
    if _ai_ready():
        try:
            data = _ask_vision(CROWD_PROMPT, image_bytes, mime)
            return {"people": max(0, int(data.get("people", 0))), "note": str(data.get("note", ""))}, backend_name()
        except Exception as e:  # noqa: BLE001
            how = f"示範模式（AI 呼叫失敗：{e}）"
    else:
        how = "示範模式（未設定金鑰，結果為模擬）"
    rng = random.Random(hashlib.sha256(image_bytes).hexdigest())
    return {"people": rng.randint(0, 12), "note": "模擬結果"}, how


def analyze_shelf(image_bytes: bytes, mime: str, shelves: dict[str, str]) -> tuple[dict, str]:
    """回傳 ({"shelves": {類別: plenty/few/empty}, "note": str}, 模式說明)。看不到的類別不列出。"""
    valid = {"plenty", "few", "empty"}
    if _ai_ready():
        try:
            cats = "、".join(f"{k}（{v}）" for k, v in shelves.items())
            data = _ask_vision(SHELF_PROMPT.format(cats=cats), image_bytes, mime)
            got = {k: v for k, v in dict(data.get("shelves", {})).items() if k in shelves and v in valid}
            return {"shelves": got, "note": str(data.get("note", ""))}, backend_name()
        except Exception as e:  # noqa: BLE001
            how = f"示範模式（AI 呼叫失敗：{e}）"
    else:
        how = "示範模式（未設定金鑰，結果為模擬）"
    rng = random.Random(hashlib.sha256(image_bytes).hexdigest())
    return {"shelves": {k: rng.choice(sorted(valid)) for k in shelves}, "note": "模擬結果"}, how
