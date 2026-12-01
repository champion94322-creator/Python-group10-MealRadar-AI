"""拍照辨識庫存。

- 設定了 Azure OpenAI 環境變數時，呼叫多模態模型辨識餐檯照片。
- 未設定或呼叫失敗時，改用「示範模式」產生模擬辨識結果，畫面會明確標示。

需要的環境變數（可寫在 .env，勿提交到 git）：
    AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT
    AZURE_OPENAI_API_VERSION（選填，預設 2024-10-21）
"""
from __future__ import annotations

import base64
import difflib
import hashlib
import json
import os
import random
from pathlib import Path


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


def azure_configured() -> bool:
    return all(os.getenv(k) for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"))


def match_item(name: str, menu_names: list[str]) -> str | None:
    """用字串相似度把 AI 回傳的品名對應到菜單品名。"""
    if name in menu_names:
        return name
    hits = difflib.get_close_matches(name, menu_names, n=1, cutoff=0.4)
    return hits[0] if hits else None


def _recognize_azure(image_bytes: bytes, mime: str, menu_names: list[str]) -> list[dict]:
    from openai import AzureOpenAI  # 只有啟用 Azure 時才需要安裝 openai

    client = AzureOpenAI(
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    )
    b64 = base64.b64encode(image_bytes).decode()
    resp = client.chat.completions.create(
        model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": PROMPT.format(names="、".join(menu_names))},
            {"role": "user", "content": [
                {"type": "text", "text": "請辨識這張照片，回傳 JSON。"},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ]},
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    return [{"item_name": str(x["item_name"]), "count": max(0, int(x["count"]))} for x in data.get("items", [])]


def _recognize_demo(image_bytes: bytes, current_qty: dict[str, int]) -> list[dict]:
    """示範模式：以照片內容雜湊當亂數種子，在目前庫存附近產生可重現的模擬數量。"""
    rng = random.Random(hashlib.sha256(image_bytes).hexdigest())
    return [{"item_name": name, "count": max(0, qty + rng.randint(-2, 1))} for name, qty in current_qty.items()]


def recognize(image_bytes: bytes, mime: str, current_qty: dict[str, int]) -> tuple[list[dict], str]:
    """回傳 (辨識結果, 模式說明)。current_qty 是 {菜單品名: 目前份數}。"""
    if azure_configured():
        try:
            return _recognize_azure(image_bytes, mime, list(current_qty)), "Azure OpenAI"
        except Exception as e:  # noqa: BLE001 — Demo 不能中斷，失敗就退回示範模式
            return _recognize_demo(image_bytes, current_qty), f"示範模式（Azure 呼叫失敗：{e}）"
    return _recognize_demo(image_bytes, current_qty), "示範模式（未設定 Azure，結果為模擬）"
