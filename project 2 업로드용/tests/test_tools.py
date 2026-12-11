"""판정 도구 테스트. 기대값은 기내짐_검산표.xlsx(무게판정 · 배터리 · 액체 · 시나리오 시트)의 값이다.

한도 숫자는 검산표 「규정」 시트의 값(= 규정 문서의 값)을 테스트 입력으로 넘긴다.
"""
import pandas as pd
import pytest

import tools

# 검산표 「규정」 시트의 값 (테스트 입력)
CABIN_KG, CHECKED_KG, FEE, HARD_KG = 10, 15, 15000, 32
MAX_COUNT, MAX_WH, APPROVAL_WH = 2, 160, 100
MAX_ML, MAX_TOTAL_ML, LIGHTER_MAX = 100, 1000, 1


def weights(tid, **kw):
    return tools.check_weights(tid, CABIN_KG, CHECKED_KG, FEE, checked_hard_max_kg=HARD_KG, **kw)


def batteries(tid):
    return tools.check_batteries(tid, MAX_COUNT, MAX_WH, APPROVAL_WH)


def cabin(tid):
    return tools.check_cabin_items(tid, MAX_ML, MAX_TOTAL_ML, LIGHTER_MAX)


# ---------- check_weights ----------

def test_weights_t01():
    r = weights("T01")
    assert r["bags"] == {"휴대": 8380, "개인": 1700, "위탁": 10580}
    assert r["cabin"] == {"total_g": 10080, "limit_g": 10000, "over_g": 80, "ok": False}
    assert r["checked"]["total_g"] == 10580
    assert r["checked"]["over_g"] == 0
    assert r["checked"]["fee"] == 0
    assert r["checked"]["hard_ok"] is True


def test_weights_t02_fee():
    r = weights("T02")
    assert r["cabin"]["total_g"] == 7270
    assert r["cabin"]["ok"] is True
    assert r["checked"]["total_g"] == 17400
    assert r["checked"]["over_g"] == 2400
    assert r["checked"]["fee"] == 45000


def test_weights_t03_no_checked_bag():
    r = weights("T03")
    assert r["cabin"]["total_g"] == 5850
    assert r["cabin"]["ok"] is True
    assert r["checked"]["total_g"] == 0
    assert r["checked"]["fee"] == 0


def test_weights_t01_move_liquids_to_checked():
    r = weights("T01", move_to_checked=["스킨(150ml 용기)", "렌즈 세척액"])
    assert r["moved"] == ["스킨(150ml 용기)", "렌즈 세척액"]
    assert r["cabin"]["total_g"] == 9740
    assert r["cabin"]["ok"] is True
    assert r["checked"]["total_g"] == 10920
    assert r["checked"]["fee"] == 0


def test_weights_t02_remove_camping_battery():
    r = weights("T02", remove=["캠핑용 배터리"])
    assert r["checked"]["total_g"] == 16200
    assert r["checked"]["over_g"] == 1200
    assert r["checked"]["fee"] == 30000


def test_weights_power_bank_cannot_move_to_checked():
    r = weights("T01", move_to_checked=["보조배터리 A"])
    assert r["moved"] == []
    assert r["rejected"] == [{"item": "보조배터리 A", "reason": "위탁으로 옮길 수 없는 물건"}]
    assert r["cabin"]["total_g"] == 10080  # 옮기지 않았으므로 그대로
    assert r["checked"]["total_g"] == 10580


def test_weights_unknown_traveler():
    with pytest.raises(ValueError, match="데이터에 없는 여행자"):
        weights("T09")


def test_weights_unknown_item():
    with pytest.raises(ValueError, match="짐에 없는 물품"):
        weights("T01", remove=["텐트"])


def test_weights_exactly_limit_passes(monkeypatch):
    """경계값: 기내 정확히 10,000g은 통과, 위탁 15,001g은 1kg으로 올림."""
    fake = pd.DataFrame({
        "traveler_id": ["X1", "X1", "X1"],
        "bag": ["휴대", "개인", "위탁"],
        "category": ["가방", "가방", "가방"],
        "item": ["a", "b", "c"],
        "qty": [1, 1, 1],
        "weight_g": [8000, 2000, 15001],
        "volume_ml": [None] * 3, "mah": [None] * 3, "voltage_mv": [None] * 3,
    })
    monkeypatch.setattr(tools, "load_items", lambda: fake)
    r = weights("X1")
    assert r["cabin"]["total_g"] == 10000
    assert r["cabin"]["over_g"] == 0
    assert r["cabin"]["ok"] is True
    assert r["checked"]["over_g"] == 1
    assert r["checked"]["fee"] == 15000


# ---------- check_batteries ----------

def test_batteries_t01_count_over():
    r = batteries("T01")
    assert [b["wh"] for b in r["batteries"]] == [74.0, 37.0, 37.0]
    assert all(b["status"] == "가능" for b in r["batteries"])
    assert r["count"] == 3
    assert r["count_over"] == 1


def test_batteries_t02_approval_and_forbidden():
    r = batteries("T02")
    by_item = {b["item"]: b for b in r["batteries"]}
    big = by_item["대용량 보조배터리"]
    camp = by_item["캠핑용 배터리"]
    assert big["wh"] == 111.0 and big["status"] == "승인 필요" and big["in_checked"] is False
    assert camp["wh"] == 185.0 and camp["status"] == "반입 불가" and camp["in_checked"] is True
    assert r["count"] == 2
    assert r["count_over"] == 0


def test_batteries_t03_info_none():
    r = batteries("T03")
    assert len(r["batteries"]) == 1
    b = r["batteries"][0]
    assert b["wh"] is None
    assert b["status"] == "정보 없음"
    assert r["count"] == 1
    assert r["count_over"] == 0


def test_batteries_wh_is_exact():
    """3.7을 소수로 곱하면 74.00000000000001 같은 값이 나올 수 있다. 정수 계산이면 정확히 74.0."""
    r = batteries("T01")
    assert r["batteries"][0]["wh"] == 74.0
    assert repr(r["batteries"][0]["wh"]) == "74.0"


# ---------- check_cabin_items ----------

def test_cabin_t01_liquids():
    r = cabin("T01")
    liq = r["liquids"]
    assert liq["over_items"] == [{"item": "스킨(150ml 용기)", "volume_ml": 150},
                                 {"item": "렌즈 세척액", "volume_ml": 120}]
    assert liq["unknown_items"] == []
    assert liq["ok_total_ml"] == 150  # 선크림 50 + 클렌징폼 100
    assert liq["total_ok"] is True


def test_cabin_100ml_passes():
    over_names = [o["item"] for o in cabin("T01")["liquids"]["over_items"]]
    assert "클렌징폼" not in over_names  # 정확히 100ml는 통과


def test_cabin_shampoo_in_checked_is_ignored():
    over_names = [o["item"] for o in cabin("T01")["liquids"]["over_items"]]
    assert "샴푸(300ml)" not in over_names  # 위탁 액체는 기내 규정 대상이 아님


def test_cabin_t01_lighter_in_checked():
    lt = cabin("T01")["lighters"]
    assert lt["count"] == 1
    assert lt["in_bag"] == [{"item": "라이터", "bag": "위탁"}]
    assert lt["ok"] is False


def test_cabin_t02():
    r = cabin("T02")
    assert r["liquids"]["ok_total_ml"] == 50
    assert r["liquids"]["over_items"] == []
    assert r["lighters"] == {"count": 0, "in_bag": [], "ok": True}


def test_cabin_t03_perfume_info_none():
    liq = cabin("T03")["liquids"]
    assert liq["unknown_items"] == ["향수(용량 모름)"]
    assert liq["over_items"] == []
    assert liq["ok_total_ml"] == 0
