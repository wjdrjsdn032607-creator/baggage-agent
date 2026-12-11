"""draw_chart 테스트. 차트에 그린 막대 · 선의 값이 데이터(검산표)와 같은지 확인한다."""
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

import tools

WEIGHT_LIMITS = {"cabin_max_kg": 10, "checked_max_kg": 15}
BATTERY_LIMITS = {"approval_wh": 100, "max_wh": 160}


def bars(result):
    ax = result["figure"].axes[0]
    return ax, list(ax.patches)


def hline_values(ax):
    return sorted({round(seg[0][1]) for coll in ax.collections for seg in coll.get_segments()})


def vline_values(ax):
    return sorted({round(line.get_xdata()[0]) for line in ax.get_lines()})


def test_weight_chart_t01():
    r = tools.draw_chart("T01", "weight", WEIGHT_LIMITS)
    assert r["result"] == "chart_ok"
    assert isinstance(r["figure"], Figure)
    ax, patches = bars(r)
    # 기내 막대 = 휴대 + 개인(쌓음), 위탁 막대
    assert [round(p.get_height()) for p in patches] == [8380, 1700, 10580]
    assert round(patches[1].get_y() + patches[1].get_height()) == 10080
    assert hline_values(ax) == [10000, 15000]
    # 기내는 80g 초과 → 빨강, 위탁은 한도 안 → 파랑
    assert to_hex(patches[0].get_facecolor()) == tools.COLOR_CRITICAL
    assert to_hex(patches[2].get_facecolor()) == tools.COLOR_OK
    assert r["values"]["기내"] == 10080 and r["values"]["기내_초과"] is True


def test_weight_chart_t02_checked_over():
    r = tools.draw_chart("T02", "weight", WEIGHT_LIMITS)
    _, patches = bars(r)
    assert round(patches[2].get_height()) == 17400
    assert to_hex(patches[2].get_facecolor()) == tools.COLOR_CRITICAL
    assert to_hex(patches[0].get_facecolor()) == tools.COLOR_OK


def test_weight_chart_without_limits_has_no_lines():
    r = tools.draw_chart("T01", "weight")
    ax, patches = bars(r)
    assert hline_values(ax) == []
    assert all(to_hex(p.get_facecolor()) == tools.COLOR_OK for p in patches)


def test_battery_chart_t02():
    r = tools.draw_chart("T02", "battery", BATTERY_LIMITS)
    ax, patches = bars(r)
    assert [round(p.get_width(), 1) for p in patches] == [111.0, 185.0]
    assert [to_hex(p.get_facecolor()) for p in patches] == [tools.COLOR_WARNING, tools.COLOR_CRITICAL]
    assert vline_values(ax) == [100, 160]
    assert r["values"]["status"] == ["승인 필요", "반입 불가"]


def test_battery_chart_t01():
    r = tools.draw_chart("T01", "battery", BATTERY_LIMITS)
    _, patches = bars(r)
    assert [round(p.get_width(), 1) for p in patches] == [74.0, 37.0, 37.0]
    assert r["values"]["wh"] == [74.0, 37.0, 37.0]


def test_battery_chart_t03_info_none_has_no_bar():
    r = tools.draw_chart("T03", "battery", BATTERY_LIMITS)
    _, patches = bars(r)
    assert patches == []
    assert r["values"]["wh"] == [None]
    assert r["values"]["status"] == ["정보 없음"]


@pytest.mark.parametrize("kind, limits, message", [
    ("pie", None, "kind"),
    ("weight", {"max_wh": 160}, "쓸 수 없는 한도"),
    ("battery", {"max_wh": -1}, "0 이상의 정수"),
    ("battery", {"max_wh": 160.5}, "0 이상의 정수"),
])
def test_invalid_input(kind, limits, message):
    with pytest.raises(ValueError, match=message):
        tools.draw_chart("T01", kind, limits)


def test_unknown_traveler():
    with pytest.raises(ValueError, match="데이터에 없는 여행자"):
        tools.draw_chart("T09", "weight", WEIGHT_LIMITS)
