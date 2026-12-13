"""上傳照片的安全檢查：檔案太大、解壓縮炸彈、偽裝成圖片的檔案都要擋下，而且不能把伺服器拖垮。"""
import struct
import zlib
from io import BytesIO

import pytest
from PIL import Image

import trial as T


def _png_header(width: int, height: int) -> bytes:
    """只有檔頭的 PNG：宣稱很大，實際幾乎沒有內容（模擬解壓縮炸彈，測試時不會真的吃掉記憶體）。"""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00" * 100)) + chunk(b"IEND", b"")


def _photo(fmt="JPEG", size=(640, 480)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (120, 160, 200)).save(buf, fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_normal_photo_passes(fmt):
    assert T.check_image(_photo(fmt)) is None


def test_decompression_bomb_rejected_without_decoding():
    bomb = _png_header(50_000, 50_000)          # 25 億像素，檔案不到 1 KB
    assert len(bomb) < 1024
    assert "解析度太高" in T.check_image(bomb) or "無法讀取" in T.check_image(bomb)
    with pytest.raises(ValueError):
        T.blur_faces(bomb)


def test_just_over_pixel_limit_rejected():
    assert "解析度太高" in T.check_image(_png_header(8000, 5001))   # 4000.8 萬像素
    assert T.check_image(_png_header(8000, 5000)) is None          # 剛好 4000 萬


def test_too_large_file_rejected():
    big = _photo() + b"\x00" * (T.MAX_UPLOAD_MB * 1024 * 1024)
    assert "太大" in T.check_image(big)


@pytest.mark.parametrize("data", [b"not an image", b"", b"<script>alert(1)</script>"])
def test_non_image_rejected(data):
    assert "無法讀取" in T.check_image(data)


def test_other_formats_rejected():
    assert "只接受" in T.check_image(_photo("GIF"))


def test_streamlit_upload_limit_matches():
    import tomllib
    from pathlib import Path
    cfg = tomllib.loads((Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml").read_text("utf-8"))
    assert cfg["server"]["maxUploadSize"] == T.MAX_UPLOAD_MB
    assert cfg["server"]["address"] == "127.0.0.1"


def test_prepare_photo_returns_blurred_jpeg():
    jpeg, faces, problem = T.prepare_photo(_photo("PNG"))
    assert problem is None and jpeg[:2] == b"\xff\xd8" and faces == 0


def test_blur_failure_never_returns_original(monkeypatch):
    def broken(_):
        raise RuntimeError("人臉模型壞掉")
    monkeypatch.setattr(T, "blur_faces", broken)
    original = _photo()
    jpeg, faces, problem = T.prepare_photo(original)
    assert jpeg is None and "不會送出" in problem


def test_bad_photo_never_returns_bytes():
    jpeg, _, problem = T.prepare_photo(_png_header(50_000, 50_000))
    assert jpeg is None and problem


def test_report_tab_only_sends_prepared_photo():
    """Streamlit 的模擬工具不能模擬上傳檔案，所以改檢查程式碼：
    回報頁一定先經過 prepare_photo，送給 AI 的只有模糊後的 JPEG，沒有任何送出原圖的寫法。"""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "trial_app.py").read_text("utf-8")
    assert "T.prepare_photo(photo.getvalue())" in src
    assert 'analyze_crowd(jpeg, "image/jpeg")' in src and 'analyze_shelf(jpeg, "image/jpeg"' in src
    assert "photo.type" not in src and "blur_faces" not in src
