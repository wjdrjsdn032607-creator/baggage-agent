"""판정 도구: check_weights, check_batteries, check_cabin_items, 차트 도구: draw_chart.

- 규정 숫자(한도, 요금, 개수, 용량)는 이 파일에 상수로 적지 않는다. 모두 매개변수로 받는다
  (에이전트가 search_rules로 찾은 값을 넘긴다).
- 무게는 그램 정수, 배터리는 mAh × mV 정수로 계산한다. 소수는 화면 표시용으로만 쓴다.
- 빈칸(NaN)은 0으로 바꾸지 않고 「정보 없음」으로 돌려준다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

CABIN_BAGS = ("휴대", "개인")
CHECKED_BAG = "위탁"
# 위탁으로 옮길 수 없는 물건의 분류 (규정 숫자가 아니라 분류 이름)
NOT_MOVABLE_TO_CHECKED = ("보조배터리", "라이터")

INFO_NONE = "정보 없음"


def load_travelers() -> pd.DataFrame:
    """data/travelers.csv를 읽는다.

    반환: traveler_id, trip, seat_class, note 열을 가진 DataFrame
    """
    return pd.read_csv(DATA_DIR / "travelers.csv", encoding="utf-8")


def load_items() -> pd.DataFrame:
    """data/items.csv를 읽는다. 빈칸은 NaN 그대로 둔다.

    반환: traveler_id, bag, category, item, qty, weight_g, volume_ml, mah, voltage_mv 열을 가진 DataFrame
    """
    return pd.read_csv(DATA_DIR / "items.csv", encoding="utf-8")


def _items_of(traveler_id: str) -> pd.DataFrame:
    """한 여행자의 짐만 골라 돌려준다. 데이터에 없는 여행자면 ValueError."""
    items = load_items()
    mine = items[items["traveler_id"] == traveler_id].copy()
    if mine.empty:
        raise ValueError(f"데이터에 없는 여행자입니다: {traveler_id}")
    mine["total_g"] = mine["qty"].astype(int) * mine["weight_g"].astype(int)
    return mine


def _fee(over_g: int, fee_per_kg: int) -> int:
    """초과 g를 1kg 단위로 올려 요금을 계산한다. 소수를 거치지 않는다."""
    return (over_g + 999) // 1000 * fee_per_kg


def check_weights(traveler_id: str, cabin_max_kg: int, checked_max_kg: int, fee_per_kg: int,
                  checked_hard_max_kg: int | None = None,
                  move_to_checked: list[str] | None = None,
                  remove: list[str] | None = None) -> dict:
    """가방별 무게 합계와 기내 · 위탁 한도, 초과 요금을 계산한다 (Pandas 집계).

    입력:
        traveler_id: 여행자 ID (예: "T01")
        cabin_max_kg: 기내(휴대 + 개인) 무게 한도(kg) — 규정에서 찾은 값
        checked_max_kg: 위탁 무료 무게 한도(kg) — 규정에서 찾은 값
        fee_per_kg: 초과 1kg당 요금(원) — 규정에서 찾은 값
        checked_hard_max_kg: 위탁 가방 1개 최대 무게(kg). None이면 판정하지 않는다
        move_to_checked: 기내에서 위탁으로 옮길 물품 이름 목록. 보조배터리 · 라이터는 옮기지 않고 거부한다
        remove: 짐에서 뺄 물품 이름 목록
    반환:
        {"bags": {"휴대": g, "개인": g, "위탁": g},
         "cabin": {"total_g", "limit_g", "over_g", "ok"},
         "checked": {"total_g", "limit_g", "over_g", "fee", "hard_ok"},
         "moved": [...], "removed": [...], "rejected": [{"item", "reason"}]}
    """
    df = _items_of(traveler_id)
    move_to_checked = list(move_to_checked or [])
    remove = list(remove or [])

    for name in remove + move_to_checked:
        if name not in set(df["item"]):
            raise ValueError(f"{traveler_id}의 짐에 없는 물품입니다: {name}")

    removed = []
    for name in remove:
        df = df[df["item"] != name]
        removed.append(name)

    moved, rejected = [], []
    for name in move_to_checked:
        rows = df[df["item"] == name]
        if rows.empty:  # 앞에서 remove로 이미 뺀 물건
            rejected.append({"item": name, "reason": "이미 짐에서 뺀 물건입니다"})
            continue
        if rows["category"].isin(NOT_MOVABLE_TO_CHECKED).any():
            rejected.append({"item": name, "reason": "위탁으로 옮길 수 없는 물건"})
            continue
        if not rows["bag"].isin(CABIN_BAGS).any():
            rejected.append({"item": name, "reason": "이미 위탁에 있는 물건입니다"})
            continue
        df.loc[(df["item"] == name) & df["bag"].isin(CABIN_BAGS), "bag"] = CHECKED_BAG
        moved.append(name)

    by_bag = df.groupby("bag")["total_g"].sum()
    bags = {bag: int(by_bag.get(bag, 0)) for bag in (*CABIN_BAGS, CHECKED_BAG)}

    cabin_total = bags["휴대"] + bags["개인"]
    cabin_limit = cabin_max_kg * 1000
    cabin_over = max(0, cabin_total - cabin_limit)

    checked_total = bags[CHECKED_BAG]
    checked_limit = checked_max_kg * 1000
    checked_over = max(0, checked_total - checked_limit)
    hard_ok = None if checked_hard_max_kg is None else checked_total <= checked_hard_max_kg * 1000

    return {
        "bags": bags,
        "cabin": {"total_g": cabin_total, "limit_g": cabin_limit, "over_g": cabin_over,
                  "ok": cabin_total <= cabin_limit},
        "checked": {"total_g": checked_total, "limit_g": checked_limit, "over_g": checked_over,
                    "fee": _fee(checked_over, fee_per_kg), "hard_ok": hard_ok},
        "moved": moved,
        "removed": removed,
        "rejected": rejected,
    }


def check_batteries(traveler_id: str, max_count: int, max_wh: int, approval_wh: int) -> dict:
    """보조배터리마다 Wh를 계산하고 용량 · 위치 · 개수를 판정한다 (NumPy 배열 · 논리 인덱싱).

    입력:
        traveler_id: 여행자 ID
        max_count: 1인 최대 개수 — 규정에서 찾은 값
        max_wh: 1개당 최대 용량(Wh) — 규정에서 찾은 값. 넘으면 「반입 불가」
        approval_wh: 이 값을 넘으면 「승인 필요」(Wh) — 규정에서 찾은 값
    반환:
        {"batteries": [{"item", "bag", "wh", "status", "in_checked"}],
         "count": 개수, "count_over": 한도를 넘은 개수}
        wh는 소수 첫째 자리(표시용), 정보가 없으면 None. status는 가능 / 승인 필요 / 반입 불가 / 정보 없음
    """
    df = _items_of(traveler_id)
    bat = df[df["category"] == "보조배터리"]

    mah = bat["mah"].to_numpy(dtype=float)
    mv = bat["voltage_mv"].to_numpy(dtype=float)
    known = ~np.isnan(mah) & ~np.isnan(mv)

    # 정수 곱: mAh × mV = Wh × 1,000,000
    product = np.zeros(len(bat), dtype=np.int64)
    product[known] = mah[known].astype(np.int64) * mv[known].astype(np.int64)

    status = np.full(len(bat), INFO_NONE, dtype=object)
    status[known] = "가능"
    status[known & (product > approval_wh * 1_000_000)] = "승인 필요"
    status[known & (product > max_wh * 1_000_000)] = "반입 불가"

    in_checked = bat["bag"].to_numpy() == CHECKED_BAG

    batteries = []
    for i, (item, bag) in enumerate(zip(bat["item"], bat["bag"])):
        batteries.append({
            "item": item,
            "bag": bag,
            "wh": round(int(product[i]) / 1_000_000, 1) if known[i] else None,
            "status": str(status[i]),
            "in_checked": bool(in_checked[i]),
        })

    count = int(bat["qty"].astype(int).sum())
    return {"batteries": batteries, "count": count, "count_over": max(0, count - max_count)}


def check_cabin_items(traveler_id: str, max_ml: int, max_total_ml: int, lighter_max: int) -> dict:
    """기내 액체의 용기별 용량 · 합계와 라이터 개수 · 위치를 판정한다 (Pandas 필터링).

    입력:
        traveler_id: 여행자 ID
        max_ml: 기내 액체 용기 1개 최대 용량(ml) — 규정에서 찾은 값 (이하는 통과)
        max_total_ml: 기내 액체 합계 최대(ml) — 규정에서 찾은 값
        lighter_max: 1인 라이터 최대 개수 — 규정에서 찾은 값
    반환:
        {"liquids": {"over_items": [{"item", "volume_ml"}], "unknown_items": [이름],
                     "ok_total_ml": 통과 용기 합계, "total_ok": bool},
         "lighters": {"count", "in_bag": [{"item", "bag"}], "ok"}}
        라이터는 몸에 지녀야 하므로 가방(휴대 · 개인 · 위탁)에 든 것은 in_bag에 넣고 위반으로 본다
    """
    df = _items_of(traveler_id)

    liquids = df[(df["category"] == "액체") & df["bag"].isin(CABIN_BAGS)]
    unknown = liquids[liquids["volume_ml"].isna()]
    known = liquids[liquids["volume_ml"].notna()]
    over = known[known["volume_ml"] > max_ml]
    ok = known[known["volume_ml"] <= max_ml]
    ok_total_ml = int((ok["volume_ml"].astype(int) * ok["qty"].astype(int)).sum())

    lighters = df[df["category"] == "라이터"]
    lighter_count = int(lighters["qty"].astype(int).sum())
    in_bag = [{"item": i, "bag": b} for i, b in zip(lighters["item"], lighters["bag"])]

    return {
        "liquids": {
            "over_items": [{"item": i, "volume_ml": int(v)} for i, v in zip(over["item"], over["volume_ml"])],
            "unknown_items": unknown["item"].tolist(),
            "ok_total_ml": ok_total_ml,
            "total_ok": ok_total_ml <= max_total_ml,
        },
        "lighters": {
            "count": lighter_count,
            "in_bag": in_bag,
            "ok": lighter_count <= lighter_max and not in_bag,
        },
    }


# ---------- 차트 ----------

# 색: 기본 막대는 파랑, 한도 초과 · 반입 불가는 빨강(critical), 승인 필요는 노랑(warning).
# 색만으로 뜻을 전하지 않도록 막대 옆에 숫자와 판정 글자를 함께 적는다.
COLOR_OK = "#257de0"
COLOR_WARNING = "#fbb315"
COLOR_CRITICAL = "#dc3c3d"
COLOR_TEXT = "#191919"
COLOR_TEXT_2 = "#666666"
COLOR_GRID = "#e7e7e7"
COLOR_AXIS = "#c2c2c2"

KOREAN_FONTS = ("NanumGothic", "Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic", "Noto Sans CJK KR")
LIMIT_KEYS = {"weight": {"cabin_max_kg", "checked_max_kg"}, "battery": {"approval_wh", "max_wh"}}


def _korean_font() -> str | None:
    """설치된 한글 글꼴 이름 하나를 돌려준다. 없으면 None (배포 서버는 packages.txt의 fonts-nanum으로 설치)."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next((name for name in KOREAN_FONTS if name in installed), None)


def _new_figure(width: float, height: float):
    fig = Figure(figsize=(width, height), dpi=110)
    font = _korean_font()
    ax = fig.add_subplot()
    if font:
        for text in (ax.title, ax.xaxis.label, ax.yaxis.label):
            text.set_fontfamily(font)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLOR_AXIS)
    ax.tick_params(colors=COLOR_TEXT_2, length=0)
    ax.set_axisbelow(True)
    return fig, ax, font


def _apply_font(fig: Figure, font: str | None) -> None:
    if font:
        for text in fig.findobj(lambda o: hasattr(o, "set_fontfamily")):
            text.set_fontfamily(font)


def _weight_chart(df: pd.DataFrame, limits: dict):
    by_bag = df.groupby("bag")["total_g"].sum()
    carry, personal, checked = (int(by_bag.get(b, 0)) for b in ("휴대", "개인", CHECKED_BAG))
    cabin = carry + personal
    cabin_limit = limits["cabin_max_kg"] * 1000 if "cabin_max_kg" in limits else None
    checked_limit = limits["checked_max_kg"] * 1000 if "checked_max_kg" in limits else None
    cabin_over = cabin_limit is not None and cabin > cabin_limit
    checked_over = checked_limit is not None and checked > checked_limit

    fig, ax, font = _new_figure(6.4, 4.0)
    width = 0.5
    cabin_color = COLOR_CRITICAL if cabin_over else COLOR_OK
    ax.bar(0, carry, width, color=cabin_color, edgecolor="white", linewidth=2)
    ax.bar(0, personal, width, bottom=carry, color=cabin_color, edgecolor="white", linewidth=2)
    ax.bar(1, checked, width, color=COLOR_CRITICAL if checked_over else COLOR_OK, edgecolor="white", linewidth=2)

    top = max(cabin, checked, cabin_limit or 0, checked_limit or 0) or 1000
    # 기내 막대 안쪽: 휴대 · 개인 구간 이름
    for bottom, value, name in ((0, carry, "휴대"), (carry, personal, "개인")):
        if value >= top * 0.08:
            ax.text(0, bottom + value / 2, f"{name}\n{value:,}g", ha="center", va="center",
                    color="white", fontsize=9)

    for x, total, limit, over in ((0, cabin, cabin_limit, cabin_over), (1, checked, checked_limit, checked_over)):
        label = f"{total:,}g" if total else "없음"
        if over:
            label += f"\n{total - limit:,}g 초과"
        ax.text(x, total + top * 0.02, label, ha="center", va="bottom", color=COLOR_TEXT, fontsize=10,
                fontweight="bold" if over else "normal")
        if limit is not None:
            ax.hlines(limit, x - width * 0.75, x + width * 0.75, colors=COLOR_TEXT_2, linestyles="--", linewidth=1.5)
            ax.text(x + width * 0.78, limit, f"한도\n{limit:,}g", va="center", ha="left", color=COLOR_TEXT_2, fontsize=8)

    ax.set_xticks([0, 1], ["기내 (휴대 + 개인)", "위탁"])
    ax.set_xlim(-0.6, 1.85)
    ax.set_ylim(0, top * 1.25)
    ax.yaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    ax.set_ylabel("무게 (g)", color=COLOR_TEXT_2)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.8)
    ax.set_title("가방별 무게와 한도", loc="left", color=COLOR_TEXT, fontsize=12)
    _apply_font(fig, font)
    fig.tight_layout()

    values = {"휴대": carry, "개인": personal, "기내": cabin, "위탁": checked,
              "기내_초과": cabin_over, "위탁_초과": checked_over}
    return fig, values


def _battery_chart(df: pd.DataFrame, limits: dict):
    bat = df[df["category"] == "보조배터리"]
    mah = bat["mah"].to_numpy(dtype=float)
    mv = bat["voltage_mv"].to_numpy(dtype=float)
    known = ~np.isnan(mah) & ~np.isnan(mv)
    product = np.zeros(len(bat), dtype=np.int64)
    product[known] = mah[known].astype(np.int64) * mv[known].astype(np.int64)
    wh = product / 1_000_000  # 표시용

    approval = limits.get("approval_wh")
    max_wh = limits.get("max_wh")
    names = [f"{item} ({bag})" for item, bag in zip(bat["item"], bat["bag"])]

    fig, ax, font = _new_figure(6.4, 1.2 + 0.55 * max(len(bat), 1))
    right = max([*wh[known], approval or 0, max_wh or 0, 1])
    statuses = []
    for i, name in enumerate(names):
        y = len(names) - 1 - i  # 위에서부터 데이터 순서대로
        if not known[i]:
            statuses.append(INFO_NONE)
            ax.text(0, y, "  정보 없음 (mAh · 전압 모름)", va="center", ha="left", color=COLOR_TEXT_2, fontsize=9)
            continue
        status, color = "", COLOR_OK
        if approval is not None and max_wh is not None:
            status, color = "가능", COLOR_OK
            if product[i] > approval * 1_000_000:
                status, color = "승인 필요", COLOR_WARNING
            if product[i] > max_wh * 1_000_000:
                status, color = "반입 불가", COLOR_CRITICAL
        statuses.append(status or None)
        ax.barh(y, wh[i], height=0.55, color=color, edgecolor="white", linewidth=2)
        label = f" {wh[i]:.1f}Wh" + (f" · {status}" if status else "")
        ax.text(wh[i], y, label, va="center", ha="left", color=COLOR_TEXT, fontsize=9, zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})

    for limit, name in ((approval, "승인 기준"), (max_wh, "최대")):
        if limit is not None:
            ax.axvline(limit, color=COLOR_TEXT_2, linestyle="--", linewidth=1.5)
            # 선 이름은 그림 영역 바로 위에 적어 점선과 겹치지 않게 한다
            ax.text(limit, 1.01, f"{name} {limit}Wh", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", color=COLOR_TEXT_2, fontsize=8)

    if not names:
        ax.text(0.5, 0.5, "보조배터리 없음", transform=ax.transAxes, ha="center", color=COLOR_TEXT_2)
    ax.set_yticks(range(len(names)), list(reversed(names)))
    ax.set_ylim(-0.6, len(names) - 0.4 + 0.5)
    ax.set_xlim(0, right * 1.35)
    ax.set_xlabel("용량 (Wh)", color=COLOR_TEXT_2)
    ax.grid(axis="x", color=COLOR_GRID, linewidth=0.8)
    ax.set_title("보조배터리 용량과 기준", loc="left", color=COLOR_TEXT, fontsize=12, pad=18)
    _apply_font(fig, font)
    fig.tight_layout()

    values = {"items": names, "wh": [round(float(w), 1) if k else None for w, k in zip(wh, known)],
              "status": statuses}
    return fig, values


def draw_chart(traveler_id: str, kind: str, limits: dict | None = None) -> dict:
    """가방별 무게 막대 + 한도선, 또는 보조배터리별 Wh 막대 + 기준선을 그린다.

    입력:
        traveler_id: 여행자 ID
        kind: "weight"(가방별 무게) 또는 "battery"(배터리별 Wh)
        limits: 한도선 값 — 규정에서 찾은 값. 없으면 선을 긋지 않는다
            weight: {"cabin_max_kg": 기내 한도, "checked_max_kg": 위탁 무료 한도}
            battery: {"approval_wh": 승인 기준, "max_wh": 최대 용량}
    반환:
        {"result": "chart_ok", "kind": kind, "values": 차트에 그린 값, "figure": matplotlib Figure}
        figure는 화면(app.py)에 그릴 때만 쓰고, LLM에는 넘기지 않는다
        한도를 넘은 막대는 빨강, 승인 필요는 노랑으로 칠하고 글자로도 적는다
    """
    if kind not in LIMIT_KEYS:
        raise ValueError('kind는 "weight" 또는 "battery"여야 합니다')
    limits = dict(limits or {})
    unknown = set(limits) - LIMIT_KEYS[kind]
    if unknown:
        raise ValueError(f"{kind} 차트에 쓸 수 없는 한도입니다: {', '.join(sorted(unknown))}")
    for key, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{key}는 0 이상의 정수여야 합니다")

    df = _items_of(traveler_id)
    fig, values = _weight_chart(df, limits) if kind == "weight" else _battery_chart(df, limits)
    return {"result": "chart_ok", "kind": kind, "values": values, "figure": fig}
