"""app.py 화면 테스트. Streamlit AppTest로 화면을 실행하고, 실제 Gemini 대신 가짜 LLM을 넣는다."""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import agent
import app

APP = str(Path(__file__).resolve().parent.parent / "app.py")
AIR = "구름항공_수하물안내.md"


@pytest.fixture(autouse=True)
def no_real_secrets_or_network(monkeypatch, tmp_path):
    """테스트는 실제 .streamlit/secrets.toml을 읽지 않고(임시 폴더에서 실행), 진짜 Gemini도 부르지 않는다."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))

    def blocked(*args, **kwargs):
        raise AssertionError("테스트에서 실제 Gemini를 호출하면 안 됩니다")
    monkeypatch.setattr(agent, "make_gemini_llm", blocked)


def scripted(replies):
    replies = list(replies)

    def llm(system, history):
        return json.dumps(replies.pop(0), ensure_ascii=False)
    return llm


T01_WEIGHT_REPLIES = [
    {"thought": "기내 한도 검색", "action": "search_rules", "args": {"query": "기내 휴대 수하물 무게 한도"}},
    {"thought": "요금 검색", "action": "search_rules", "args": {"query": "위탁 초과 요금"}},
    {"thought": "무게 계산", "action": "check_weights",
     "args": {"traveler_id": "T01", "cabin_max_kg": 10, "checked_max_kg": 15, "fee_per_kg": 15000}},
    {"thought": "차트", "action": "draw_chart",
     "args": {"traveler_id": "T01", "kind": "weight", "limits": {"cabin_max_kg": 10, "checked_max_kg": 15}}},
    {"thought": "옮긴 뒤 다시 계산", "action": "check_weights",
     "args": {"traveler_id": "T01", "cabin_max_kg": 10, "checked_max_kg": 15, "fee_per_kg": 15000,
              "move_to_checked": ["스킨(150ml 용기)", "렌즈 세척액"]}},
    {"thought": "답", "action": "final_answer",
     "answer": {"verdict": "조치 필요", "summary": "기내 10,080g으로 80g 초과입니다.",
                "fixes": ["스킨 · 렌즈 세척액을 위탁으로 옮기면 기내 9,740g으로 통과"], "numbers_from": ["step_3", "step_5"],
                "sources": [{"doc": AIR, "location": "제1조"}]}},
]


def all_text(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    for group in (at.success, at.warning, at.error, at.info):
        parts += [e.value for e in group]
    return "\n".join(parts)


def test_app_loads_with_notice_and_examples():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert app.NOTICE in [w.value for w in at.sidebar.warning]
    labels = [b.label for b in at.button]
    for example in app.EXAMPLES:
        assert example in labels
    assert at.sidebar.selectbox[0].options == ["T01", "T02", "T03"]


def test_missing_api_key_shows_message_not_crash():
    at = AppTest.from_file(APP, default_timeout=30).run()
    next(b for b in at.button if b.label == app.EXAMPLES[0]).click().run()
    assert not at.exception
    assert any("API 키가 설정되지 않았습니다" in e.value for e in at.error)


def test_example_button_runs_agent_and_shows_result(monkeypatch):
    monkeypatch.setattr(agent, "make_gemini_llm", lambda key, model=None: scripted(T01_WEIGHT_REPLIES))
    at = AppTest.from_file(APP, default_timeout=30)
    at.secrets["GEMINI_API_KEY"] = "test-key"
    at.run()
    next(b for b in at.button if b.label == app.EXAMPLES[0]).click().run()
    assert not at.exception
    text = all_text(at)
    assert "최종 판정: 조치 필요" in text
    assert "6단계" in text and "✅ 실행" in text
    assert "구름항공_수하물안내.md 제1조" in text
    table = next(d.value for d in at.dataframe if "판정" in d.value.columns)  # 사이드바 짐 목록 표가 아닌 판정 표
    assert "80g 초과" in table["판정"].tolist()  # 원래 상태
    assert "9,740g / 한도 10,000g" in table["값"].tolist()  # 옮긴 뒤


def test_items_table_shows_info_none():
    t3 = app.items_table("T03")
    assert t3.loc[t3["물품"] == "향수(용량 모름)", "용량(ml)"].item() == "정보 없음"
    assert t3.loc[t3["물품"] == "보조배터리(라벨 확인 안 함)", "mAh"].item() == "정보 없음"
    assert t3.loc[t3["물품"] == "태블릿", "용량(ml)"].item() == ""  # 액체가 아니면 빈칸


def test_verdict_rows_from_tool_results():
    import harness  # noqa: F401  (도구 결과를 실제로 만들어 표로 옮겨 본다)
    import tools
    steps = [
        {"action": "check_batteries", "verdict": "실행",
         "args": {"traveler_id": "T02", "max_count": 2, "max_wh": 160, "approval_wh": 100},
         "result": tools.check_batteries("T02", 2, 160, 100)},
        {"action": "check_cabin_items", "verdict": "실행",
         "args": {"traveler_id": "T01", "max_ml": 100, "max_total_ml": 1000, "lighter_max": 1},
         "result": tools.check_cabin_items("T01", 100, 1000, 1)},
    ]
    table = app.verdict_rows(steps)
    rows = {(r["물품"], r["판정"]) for _, r in table.iterrows()}
    assert ("캠핑용 배터리 (위탁)", "반입 불가 · 위탁에 있음(위탁 불가)") in rows
    assert ("대용량 보조배터리 (휴대)", "승인 필요") in rows
    assert ("스킨(150ml 용기)", "기내 불가 (100ml 초과) → 위탁으로") in rows
    assert ("라이터 (위탁)", "위반 · 몸에 지녀야 함") in rows
    assert app.verdict_rows([]).empty
