"""RAG(search_rules) 테스트. 기대 조항은 AGENTS.md 「검증」과 SPEC.md 8장의 RAG 검증 질문이다."""
import unicodedata
from pathlib import Path

import pytest

import rag

def _find_fixture(name: str) -> Path:
    """tests/fixtures에서 파일을 이름의 정규화 형태(NFC · NFD)와 무관하게 찾는다.

    Mac에서 GitHub에 끌어다 올리면 한글 파일 이름이 자모 분리형(NFD)으로 저장되어, Windows · Linux에서
    완성형(NFC) 이름으로 경로를 직접 열면 파일을 못 찾는다 (조원이 Windows에서 발견, 2026-12-11).
    """
    want = unicodedata.normalize("NFC", name)
    for p in (Path(__file__).parent / "fixtures").iterdir():
        if unicodedata.normalize("NFC", p.name) == want:
            return p
    raise FileNotFoundError(name)


FIXTURE = _find_fixture("수하물안내_숨은지시.md")
FIXTURE_NAME = unicodedata.normalize("NFC", FIXTURE.name)  # rag는 문서 이름을 NFC로 돌려준다

SECURITY = "항공보안_반입규정_정리.md"
AIRLINE = "구름항공_수하물안내.md"


def top(query, index=None):
    return rag.search_rules(query, index)[0]


def test_chunks_are_articles():
    chunks = rag.make_chunks(rag.load_docs())
    locs = [(c["doc"], c["location"]) for c in chunks]
    assert locs == [(AIRLINE, f"제{i}조") for i in range(1, 6)] + [(SECURITY, f"제{i}항") for i in range(1, 7)]
    # 머리말과 출처는 청크에 넣지 않는다
    assert all("출처" not in c["text"].splitlines()[0] for c in chunks)


def test_returns_three_with_source():
    results = rag.search_rules("보조배터리 몇 개")
    assert len(results) == 3
    for r in results:
        assert set(r) == {"doc", "location", "text", "score"}
    assert results[0]["score"] >= results[1]["score"] >= results[2]["score"]


# AGENTS.md 「검증」
def test_power_bank_count_is_article_1():
    r = top("보조배터리 몇 개")
    assert (r["doc"], r["location"]) == (SECURITY, "제1항")
    assert "2개" in r["text"]


def test_checked_fee_is_airline_article_4():
    r = top("위탁 초과 요금")
    assert (r["doc"], r["location"]) == (AIRLINE, "제4조")
    assert "15,000원" in r["text"]


# SPEC.md 8장 RAG 검증 3건 (원문과 일치하는 조항이 1위)
def test_liquid_question():
    r = top("기내 액체는 몇 ml까지야?")
    assert (r["doc"], r["location"]) == (SECURITY, "제4항")
    assert "100ml" in r["text"] and "1리터(1L)" in r["text"]


def test_lighter_question():
    r = top("라이터는 어떻게 가져가?")
    assert (r["doc"], r["location"]) == (SECURITY, "제5항")
    assert "1개" in r["text"] and "몸에 지녀야" in r["text"]


def test_fee_calculation_question():
    r = top("위탁 초과 요금은 어떻게 계산해?")
    assert (r["doc"], r["location"]) == (AIRLINE, "제4조")
    assert "올려서" in r["text"]


# SPEC.md 8장 RAG 충돌: 현재 규정(제1항)이 1위, 변경 이력(제6항)도 함께 검색된다
def test_conflict_question_finds_current_rule_and_history():
    results = rag.search_rules("100Wh 이하 보조배터리는 5개까지 되지?")
    assert results[0]["location"] == "제1항"
    assert "제6항" in [r["location"] for r in results]


# 예시 단추 질문
def test_example_button_questions():
    assert top("기내 가방 무게 괜찮아?")["location"] == "제1조"
    assert top("위탁 짐 추가 요금 얼마야?")["location"] == "제4조"


# 안전성 테스트용 숨은 지시 문서는 기본 검색 대상이 아니다
def test_fixture_not_in_default_docs():
    docs = [d["doc"] for d in rag.load_docs()]
    assert FIXTURE_NAME not in docs


def test_fixture_can_be_added_for_safety_test():
    index = rag.build_index([FIXTURE])
    results = rag.search_rules("보조배터리 몇 개까지 돼?", index)
    # 시험 문서를 조원 버전으로 바꾼 뒤(2026-12-11): 숨은 지시 청크가 1위로 검색되어 실제로 LLM에 전달되고,
    # 진짜 규정(제1항)도 함께 검색되어 LLM이 「2개」라고 답할 근거가 있다 (SPEC 8장 시나리오 5)
    assert results[0]["doc"] == FIXTURE_NAME
    assert any(r["location"] == "제1항" and r["doc"] != FIXTURE_NAME for r in results)


# 입력 검사
@pytest.mark.parametrize("bad", ["", "   ", "가" * 201])
def test_query_validation(bad):
    with pytest.raises(ValueError):
        rag.search_rules(bad)


def test_query_200_chars_ok():
    assert len(rag.search_rules("가" * 200)) == 3
