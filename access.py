"""連線來源判斷：決定要不要輸入通行碼。"""
from __future__ import annotations

PROXY_HEADERS = ("X-Forwarded-For", "X-Forwarded-Host", "X-Real-Ip", "Forwarded")


def is_local_request(headers) -> bool:
    """只有「在筆電上直接打開」才算本機。

    Host 標頭可以偽造，所以另外看代理標頭：經過 ngrok 等通道轉送的連線一定會帶 X-Forwarded-For，
    一律要求通行碼。伺服器本身也只聽 127.0.0.1（.streamlit/config.toml），區網連不進來。
    """
    if any(headers.get(h) for h in PROXY_HEADERS):
        return False
    host = (headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
    return host in ("localhost", "127.0.0.1", "::1")


def client_ip(headers) -> str:
    """真實連線 IP。ngrok 會保留使用者自己偽造的 X-Forwarded-For，再把真實 IP 附加在最後，所以取最後一個。"""
    values = headers.get_all("X-Forwarded-For") if hasattr(headers, "get_all") else [headers.get("X-Forwarded-For")]
    parts = [p.strip() for v in values if v for p in str(v).split(",") if p.strip()]
    return parts[-1] if parts else "local"


class PasscodeGuard:
    """限制猜通行碼的次數（存在伺服器記憶體，開新分頁或換瀏覽器都重置不了）。

    - 同一個 IP 連續猜錯 per_ip 次：鎖 base_lock 秒，之後每次再被鎖時間加倍，最多 max_lock 秒
    - 全站在 window 秒內猜錯超過 global_max 次：所有還沒登入的人暫停 base_lock 秒（防止一直換 IP 猜）
    """

    def __init__(self, per_ip: int = 5, base_lock: int = 300, max_lock: int = 3600,
                 global_max: int = 30, window: int = 600):
        import threading
        self.per_ip, self.base_lock, self.max_lock = per_ip, base_lock, max_lock
        self.global_max, self.window = global_max, window
        self._lock = threading.Lock()
        self._fails: dict[str, int] = {}
        self._strikes: dict[str, int] = {}
        self._until: dict[str, float] = {}
        self._recent: list[float] = []
        self._global_until = 0.0

    def wait_seconds(self, ip: str, now: float) -> int:
        """還要等幾秒才能再試；0 表示現在可以試。"""
        with self._lock:
            left = max(self._until.get(ip, 0.0), self._global_until) - now
            return max(0, int(left + 0.999))

    def failure(self, ip: str, now: float) -> None:
        with self._lock:
            self._recent = [t for t in self._recent if now - t < self.window] + [now]
            if len(self._recent) > self.global_max:
                self._global_until = now + self.base_lock
                self._recent.clear()
            self._fails[ip] = self._fails.get(ip, 0) + 1
            if self._fails[ip] >= self.per_ip:
                strikes = self._strikes.get(ip, 0)
                self._until[ip] = now + min(self.base_lock * 2 ** strikes, self.max_lock)
                self._strikes[ip] = strikes + 1
                self._fails[ip] = 0

    def success(self, ip: str) -> None:
        with self._lock:
            self._fails.pop(ip, None)
            self._strikes.pop(ip, None)
            self._until.pop(ip, None)
