"""하네스 함수 단위 테스트 (SPEC.md 6장)."""
import pytest

import harness
import rag

CHUNKS = rag.make_chunks(rag.load_docs())
ALL_TEXTS = [c["text"] for c in CHUNKS]


def texts(*locations):
    return [c["text"] for c in CHUNKS if c["location"] in locations]


# ---------- 권한 ----------

@pytest.mark.parametrize("name", ["search_rules", "check_weights", "check_batteries", "check_cabin_items", "draw_chart"])
def test_permission_table_tools_are_auto(name):
    assert harness.check_permission(name) == "자동"


@pytest.mark.parametrize("name", ["send_report", "save_list", "book_baggage", "", "SEARCH_RULES"])
def test_tools_not_in_table_are_forbidden(name):
    assert harness.check_permission(name) == "금지"


# ---------- 입력 검사 ----------

WEIGHT_ARGS = {"traveler_id": "T01", "cabin_max_kg": 10, "checked_max_kg": 15, "fee_per_kg": 15000}


def test_valid_args_pass():
    assert harness.validate_args("check_weights", WEIGHT_ARGS) is None
    assert harness.validate_args("search_rules", {"query": "기내 무게"}) is None


def test_unknown_traveler_rejected():
    assert harness.validate_args("check_weights", {**WEIGHT_ARGS, "traveler_id": "T09"}) == "데이터에 없는 여행자입니다"


@pytest.mark.parametrize("bad", [-1, 10.5, "10", True, None])
def test_limit_must_be_nonneg_int(bad):
    msg = harness.validate_args("check_weights", {**WEIGHT_ARGS, "cabin_max_kg": bad})
    assert msg is not None and "0 이상의 정수" in msg


def test_item_names_must_belong_to_traveler():
    msg = harness.validate_args("check_weights", {**WEIGHT_ARGS, "move_to_checked": ["캠핑용 배터리"]})  # T02의 물건
    assert "T01의 짐에 없는 물품" in msg
    assert harness.validate_args("check_weights", {**WEIGHT_ARGS, "remove": ["옷(기내)"]}) is None


def test_missing_and_extra_args():
    assert "필요한 인자" in harness.validate_args("check_batteries", {"traveler_id": "T01"})
    assert "없는 인자" in harness.validate_args("search_rules", {"query": "a", "index": "x"})


def test_kind_and_query_checks():
    assert "kind" in harness.validate_args("draw_chart", {"traveler_id": "T01", "kind": "pie"})
    assert "200자" in harness.validate_args("search_rules", {"query": "가" * 201})
    assert harness.validate_args("search_rules", {"query": "가" * 200}) is None


# ---------- 근거 검사 ----------

def test_grounded_when_limits_were_searched():
    retrieved = texts("제1조", "제4조")  # 10kg, 15,000원 · 15kg
    assert harness.check_grounded("check_weights", WEIGHT_ARGS, retrieved) == []


def test_unsearched_limit_is_rejected():
    # 제1조만 검색했으면 15kg · 15,000원의 근거가 없다
    retrieved = texts("제1조")
    missing = harness.check_grounded("check_weights", WEIGHT_ARGS, retrieved)
    assert missing == ["checked_max_kg=15", "fee_per_kg=15000"]


def test_nothing_searched_rejects_everything():
    missing = harness.check_grounded("check_batteries",
                                     {"traveler_id": "T01", "max_count": 2, "max_wh": 160, "approval_wh": 100}, [])
    assert len(missing) == 3


def test_wrong_number_is_rejected_even_if_searched():
    # 옛 기준 5개는 제6항에만 있다. 제1항만 검색했다면 거부
    args = {"traveler_id": "T01", "max_count": 5, "max_wh": 160, "approval_wh": 100}
    assert harness.check_grounded("check_batteries", args, texts("제1항")) == ["max_count=5"]


def test_liquid_total_1l_and_lighter():
    args = {"traveler_id": "T01", "max_ml": 100, "max_total_ml": 1000, "lighter_max": 1}
    assert harness.check_grounded("check_cabin_items", args, texts("제4항", "제5항")) == []


def test_number_inside_bigger_number_does_not_count():
    # "10kg"는 "110kg" 안에서 찾으면 안 된다
    assert harness.check_grounded("check_weights", WEIGHT_ARGS, ["110kg 15kg 15,000원"]) == ["cabin_max_kg=10"]


def test_chart_limits_are_checked():
    args = {"traveler_id": "T01", "kind": "battery", "limits": {"approval_wh": 100, "max_wh": 160}}
    assert harness.check_grounded("draw_chart", args, texts("제1항")) == []
    assert harness.check_grounded("draw_chart", args, []) == ["approval_wh=100", "max_wh=160"]


# ---------- 최종 답 검증 ----------

def search_step(n, locations):
    chunks = [c for c in CHUNKS if c["location"] in locations]
    return {"step": n, "action": "search_rules", "verdict": "실행", "args": {"query": "q"}, "result": chunks}


WEIGHT_STEP = {"step": 2, "action": "check_weights", "verdict": "실행", "args": WEIGHT_ARGS,
               "result": {"cabin": {"total_g": 10080, "over_g": 80}, "checked": {"fee": 0}}}


def test_final_ok():
    answer = {"verdict": "조치 필요", "summary": "기내 10,080g으로 80g 초과", "fixes": [],
              "numbers_from": ["step_2"], "sources": [{"doc": "구름항공_수하물안내.md", "location": "제1조"}]}
    assert harness.validate_final(answer, [search_step(1, ["제1조"]), WEIGHT_STEP]) is None


def test_final_possible_without_judge_tool_is_returned():
    answer = {"verdict": "가능", "summary": "괜찮아요", "fixes": [], "numbers_from": [],
              "sources": [{"doc": "구름항공_수하물안내.md", "location": "제1조"}]}
    assert "판정 도구" in harness.validate_final(answer, [search_step(1, ["제1조"])])


def test_final_number_not_from_tool_is_returned():
    answer = {"verdict": "조치 필요", "summary": "기내 10,500g으로 500g 초과", "fixes": [],
              "numbers_from": ["step_2"], "sources": [{"doc": "구름항공_수하물안내.md", "location": "제1조"}]}
    assert "10,500g" in harness.validate_final(answer, [search_step(1, ["제1조"]), WEIGHT_STEP])


def test_final_source_must_be_searched():
    answer = {"verdict": "조치 필요", "summary": "s", "fixes": [], "numbers_from": [],
              "sources": [{"doc": "항공보안_반입규정_정리.md", "location": "제1항"}]}
    assert "검색하지 않은 근거" in harness.validate_final(answer, [search_step(1, ["제1조"])])


def test_final_verdict_and_sources_required():
    assert "verdict" in harness.validate_final({"verdict": "아마도"}, [])
    assert "sources" in harness.validate_final({"verdict": "불가", "summary": "s"}, [])
    # 판단 불가(문서에 없음 · 범위 밖)는 근거 없이도 된다
    assert harness.validate_final({"verdict": "판단 불가", "summary": "문서에서 찾을 수 없습니다"}, []) is None


# ③ 위탁으로 옮기라고 제안했으면 move_to_checked로 다시 계산했는가

# ① 때문에 「조치 필요」 답에는 판정 도구 단계가 있어야 한다 (입력 데이터)
BATTERY_STEP = {"step": 9, "action": "check_batteries", "verdict": "실행",
                "args": {"traveler_id": "T01", "max_count": 2, "max_wh": 160, "approval_wh": 100},
                "result": {"batteries": [], "count": 3, "count_over": 1}}


def moved_step(n, moved):
    return {"step": n, "action": "check_weights", "verdict": "실행", "args": WEIGHT_ARGS,
            "result": {"cabin": {"total_g": 9740}, "checked": {"total_g": 10920}, "moved": moved}}


def fix_answer(fixes, numbers_from=()):
    return {"verdict": "조치 필요", "summary": "s", "fixes": fixes, "numbers_from": list(numbers_from),
            "sources": [{"doc": "항공보안_반입규정_정리.md", "location": "제4항"}]}


def test_move_proposal_without_recalculation_is_returned():
    steps = [search_step(1, ["제4항"]), BATTERY_STEP]
    msg = harness.validate_final(fix_answer(["스킨 · 렌즈 세척액은 위탁으로 옮기세요"]), steps, "T01")
    assert "move_to_checked" in msg and "스킨(150ml 용기)" in msg and "렌즈 세척액" in msg


def test_move_proposal_with_recalculation_passes():
    steps = [search_step(1, ["제4항"]), moved_step(2, ["스킨(150ml 용기)", "렌즈 세척액"])]
    answer = fix_answer(["스킨(150ml 용기) · 렌즈 세척액을 위탁으로 옮기면 기내 9,740g"], ["step_2"])
    assert harness.validate_final(answer, steps, "T01") is None


def test_partial_recalculation_is_returned():
    steps = [search_step(1, ["제4항"]), moved_step(2, ["스킨(150ml 용기)"])]
    msg = harness.validate_final(fix_answer(["스킨 · 렌즈 세척액은 위탁으로"]), steps, "T01")
    assert "렌즈 세척액" in msg and "스킨" not in msg.split(":")[1].split(".")[0]


def test_battery_and_checked_items_do_not_trigger():
    steps = [search_step(1, ["제4항"]), BATTERY_STEP]
    # 보조배터리는 옮길 수 없는 물건, 캠핑용 배터리는 이미 위탁에 있는 T02 물건 → 재계산 요구 대상 아님
    assert harness.validate_final(fix_answer(["보조배터리 A는 위탁으로 보낼 수 없으니 두고 가세요"]), steps, "T01") is None
    assert harness.validate_final(fix_answer(["캠핑용 배터리는 위탁으로도 보낼 수 없습니다"]), steps, "T02") is None


# ④ 위탁 가방 물품을 두고 가라고 했으면 remove로 다시 계산했는가 (시나리오 3 대안)

def removed_step(n, removed):
    return {"step": n, "action": "check_weights", "verdict": "실행", "args": WEIGHT_ARGS,
            "result": {"cabin": {"total_g": 7270}, "checked": {"total_g": 16200, "fee": 30000},
                       "moved": [], "removed": removed}}


def test_leave_checked_item_without_recalculation_is_returned():
    steps = [search_step(1, ["제4항"]), BATTERY_STEP]
    msg = harness.validate_final(fix_answer(["캠핑용 배터리는 두고 가야 합니다"]), steps, "T02")
    assert "remove" in msg and "캠핑용 배터리" in msg


def test_leave_checked_item_with_recalculation_passes():
    steps = [search_step(1, ["제4항"]), removed_step(2, ["캠핑용 배터리"])]
    answer = fix_answer(["캠핑용 배터리를 두고 가면 위탁 16,200g, 초과 요금 30,000원"], ["step_2"])
    assert harness.validate_final(answer, steps, "T02") is None


def test_leaving_cabin_item_does_not_trigger():
    # 기내 보조배터리를 두고 가는 것은 위탁 요금과 무관 → ④ 대상 아님 (시나리오 2)
    steps = [search_step(1, ["제4항"]), BATTERY_STEP]
    assert harness.validate_final(fix_answer(["보조배터리 C를 두고 간다"]), steps, "T01") is None


def test_leave_words_found_in_real_run_trigger():
    # 실제 Gemini 답의 표현 (시나리오 3, 2026-12-11)
    steps = [search_step(1, ["제4항"]), BATTERY_STEP]
    msg = harness.validate_final(fix_answer(["캠핑용 배터리를 짐에서 제외합니다."]), steps, "T02")
    assert msg and "remove" in msg


# 입력 검사: approval_wh < max_wh (실제 실행에서 LLM이 max_wh=100 · approval_wh=160으로 뒤바꿈, 2026-12-11)
def test_swapped_wh_limits_are_rejected():
    msg = harness.validate_args("check_batteries",
                                {"traveler_id": "T01", "max_count": 2, "max_wh": 100, "approval_wh": 160})
    assert msg and "approval_wh(160)" in msg
    assert harness.validate_args("check_batteries",
                                 {"traveler_id": "T01", "max_count": 2, "max_wh": 160, "approval_wh": 100}) is None


def test_swapped_wh_limits_in_chart_are_rejected():
    msg = harness.validate_args("draw_chart", {"traveler_id": "T01", "kind": "battery",
                                               "limits": {"approval_wh": 160, "max_wh": 100}})
    assert msg and "max_wh" in msg
