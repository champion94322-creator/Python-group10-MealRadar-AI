"""通行碼的本機判斷：Host 可以偽造，經過通道轉送的連線一律要通行碼。"""
import pytest

from access import PasscodeGuard, client_ip, is_local_request


@pytest.mark.parametrize("host", ["localhost:8501", "127.0.0.1:8501", "[::1]:8501", "localhost"])
def test_direct_local_is_local(host):
    assert is_local_request({"Host": host})


@pytest.mark.parametrize("headers", [
    {"Host": "mushiness-yo-yo-voter.ngrok-free.dev", "X-Forwarded-For": "1.2.3.4"},
    {"Host": "localhost:8501", "X-Forwarded-For": "1.2.3.4"},      # 偽造 Host 但經過 ngrok
    {"Host": "localhost:8501", "Forwarded": "for=1.2.3.4"},
    {"Host": "localhost:8501", "X-Forwarded-Host": "evil.example"},
    {"Host": "192.168.1.20:8501"},                                   # 區網 IP
    {"Host": "localhost.evil.example"},
    {},
])
def test_forwarded_or_remote_needs_passcode(headers):
    assert not is_local_request(headers)


class FakeHeaders(dict):
    """模擬 Streamlit 的標頭：同一個標頭可能有好幾個值。"""

    def get_all(self, key):
        v = self.get(key)
        return v if isinstance(v, list) else ([v] if v else [])


def test_client_ip_takes_real_ip_appended_by_ngrok():
    # 使用者自己偽造 9.9.9.9，ngrok 在最後附加真實 IP
    assert client_ip(FakeHeaders({"X-Forwarded-For": ["9.9.9.9", "61.216.174.123"]})) == "61.216.174.123"
    assert client_ip(FakeHeaders({"X-Forwarded-For": "9.9.9.9, 1.2.3.4"})) == "1.2.3.4"
    assert client_ip(FakeHeaders({})) == "local"


def test_lock_after_five_wrong_tries():
    g = PasscodeGuard()
    for _ in range(4):
        g.failure("a", 0)
    assert g.wait_seconds("a", 0) == 0
    g.failure("a", 0)
    assert g.wait_seconds("a", 0) == 300
    assert g.wait_seconds("a", 299) == 1 and g.wait_seconds("a", 300) == 0
    assert g.wait_seconds("b", 0) == 0          # 別人不受影響


def test_lock_time_doubles_and_caps():
    g = PasscodeGuard()
    t = 0
    for expected in (300, 600, 1200, 2400, 3600, 3600):
        for _ in range(5):
            g.failure("a", t)
        assert g.wait_seconds("a", t) == expected
        t += expected


def test_success_resets():
    g = PasscodeGuard()
    for _ in range(4):
        g.failure("a", 0)
    g.success("a")
    for _ in range(4):
        g.failure("a", 0)
    assert g.wait_seconds("a", 0) == 0


def test_global_limit_stops_ip_rotation():
    g = PasscodeGuard()
    for i in range(31):                           # 每次換一個 IP，都只猜錯 1 次
        g.failure(f"ip{i}", i)
    assert g.wait_seconds("someone-new", 31) > 0
    assert g.wait_seconds("someone-new", 31 + 300) == 0


def test_old_failures_leave_global_window():
    g = PasscodeGuard()
    for i in range(30):
        g.failure(f"ip{i}", i * 30)                # 30 次分散在 15 分鐘，超出 10 分鐘的就不算
    assert g.wait_seconds("x", 900) == 0
