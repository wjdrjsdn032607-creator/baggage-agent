"""하네스: 권한 · 입력 검사 · 근거 검사 · 최종 답 검증 (SPEC.md 6장).

LLM(두뇌)이 고른 행동을 실행하기 전에 이 파일의 함수들이 검사한다.
"""
import json
import re

import rag
import tools

# ---------- 권한 표 ----------
# 이 앱은 읽기 전용이라 모든 도구가 「자동」이다. 표에 없는 도구 이름(send_report, save_list 등)은 모두 금지.
PERMISSIONS = {
    "search_rules": "자동",
    "check_weights": "자동",
    "check_batteries": "자동",
    "check_cabin_items": "자동",
    "draw_chart": "자동",
}

TOOL_FUNCTIONS = {
    "search_rules": rag.search_rules,
    "check_weights": tools.check_weights,
    "check_batteries": tools.check_batteries,
    "check_cabin_items": tools.check_cabin_items,
    "draw_chart": tools.draw_chart,
}

# 도구별 인자: (필수, 선택)
ARG_SPEC = {
    "search_rules": ({"query"}, set()),
    "check_weights": ({"traveler_id", "cabin_max_kg", "checked_max_kg", "fee_per_kg"},
                      {"checked_hard_max_kg", "move_to_checked", "remove"}),
    "check_batteries": ({"traveler_id", "max_count", "max_wh", "approval_wh"}, set()),
    "check_cabin_items": ({"traveler_id", "max_ml", "max_total_ml", "lighter_max"}, set()),
    "draw_chart": ({"traveler_id", "kind"}, {"limits"}),
}

# 한도 인자 → 규정 문서에서 찾아야 하는 표기
LIMIT_UNITS = {
    "cabin_max_kg": "kg", "checked_max_kg": "kg", "checked_hard_max_kg": "kg",
    "fee_per_kg": "원",
    "max_wh": "Wh", "approval_wh": "Wh",
    "max_ml": "ml", "max_total_ml": "L",
    "max_count": "개", "lighter_max": "개",
}

JUDGE_TOOLS = {"check_weights", "check_batteries", "check_cabin_items"}
VERDICTS = ("가능", "조치 필요", "불가", "판단 불가")
QUERY_MAX_LEN = rag.QUERY_MAX_LEN


def check_permission(action: str) -> str:
    """권한 표에서 도구의 권한을 찾는다.

    입력: action — LLM이 고른 도구 이름
    반환: "자동"(실행) 또는 "금지"(표에 없음 → 차단)
    """
    return PERMISSIONS.get(action, "금지")


def _is_nonneg_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _wh_order_message(approval_wh, max_wh) -> str:
    """승인 기준 Wh가 최대 Wh보다 작지 않을 때 돌려줄 이유.

    실제 실행에서 LLM이 max_wh=100 · approval_wh=160으로 뒤바꿔 넘긴 일이 있었다. 두 숫자 모두 문서에 있어
    근거 검사로는 잡히지 않으므로, 「승인이 필요해지는 용량 < 반입할 수 있는 최대 용량」 관계를 코드로 확인한다.
    """
    return (f"approval_wh({approval_wh})는 max_wh({max_wh})보다 작아야 합니다. "
            "approval_wh는 항공사 승인이 필요해지기 시작하는 용량, max_wh는 반입할 수 있는 최대 용량입니다")


def validate_args(action: str, args: dict) -> str | None:
    """도구 입력값을 검사한다 (SPEC.md 6장).

    입력: action — 도구 이름(권한 표에 있는 것), args — LLM이 넘긴 인자
    반환: 문제가 없으면 None, 있으면 거부 이유(관찰로 돌려줄 문장)
    """
    if not isinstance(args, dict):
        return ('인자는 "args" 객체 안에 넣어야 합니다. 예: '
                '{"thought": "...", "action": "search_rules", "args": {"query": "검색어"}}')
    required, optional = ARG_SPEC[action]
    missing = required - set(args)
    if missing:
        return f"필요한 인자가 없습니다: {', '.join(sorted(missing))}"
    extra = set(args) - required - optional
    if extra:
        return f"{action}에 없는 인자입니다: {', '.join(sorted(extra))}"

    if action == "search_rules":
        query = args["query"]
        if not isinstance(query, str) or not query.strip():
            return "검색어가 비어 있습니다"
        if len(query) > QUERY_MAX_LEN:
            return f"검색어는 {QUERY_MAX_LEN}자 이하여야 합니다"
        return None

    traveler_id = args["traveler_id"]
    if traveler_id not in set(tools.load_travelers()["traveler_id"]):
        return "데이터에 없는 여행자입니다"

    for key, value in args.items():
        if value is None and key in optional:  # 선택 인자(checked_hard_max_kg)는 비워 둘 수 있다
            continue
        if key in LIMIT_UNITS and not _is_nonneg_int(value):
            return f"{key}는 0 이상의 정수여야 합니다"

    if action == "check_batteries" and not args["approval_wh"] < args["max_wh"]:
        return _wh_order_message(args["approval_wh"], args["max_wh"])

    if action == "check_weights":
        names = set(tools.load_items().query("traveler_id == @traveler_id")["item"])
        for key in ("move_to_checked", "remove"):
            value = args.get(key)
            if value is None:
                continue
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                return f"{key}는 물품 이름의 목록이어야 합니다"
            unknown = [v for v in value if v not in names]
            if unknown:
                return f"{traveler_id}의 짐에 없는 물품입니다: {', '.join(unknown)}"

    if action == "draw_chart":
        if args["kind"] not in ("weight", "battery"):
            return 'kind는 "weight" 또는 "battery"여야 합니다'
        limits = args.get("limits")
        if limits is not None:
            if not isinstance(limits, dict):
                return "limits는 JSON 객체여야 합니다"
            allowed = tools.LIMIT_KEYS[args["kind"]]
            for key, value in limits.items():
                if key not in allowed:
                    return f"{args['kind']} 차트에 쓸 수 없는 한도입니다: {key}"
                if not _is_nonneg_int(value):
                    return f"{key}는 0 이상의 정수여야 합니다"
            if {"approval_wh", "max_wh"} <= limits.keys() and not limits["approval_wh"] < limits["max_wh"]:
                return _wh_order_message(limits["approval_wh"], limits["max_wh"])
    return None


def _limit_patterns(key: str, value: int) -> list[str]:
    """한도 숫자가 문서에 적혀 있을 법한 표기(정규식)를 만든다. 앞에 다른 숫자가 붙은 경우(110kg 등)는 제외."""
    unit = LIMIT_UNITS[key]
    before = r"(?<![\d.,])"
    if unit == "원":
        return [before + f"{value:,}" + r"\s*원", before + f"{value}" + r"\s*원"]
    if unit == "L":
        pats = [before + f"{value:,}" + r"\s*ml", before + f"{value}" + r"\s*ml"]
        if value % 1000 == 0:
            pats.append(before + f"{value // 1000}" + r"\s*(?:L|리터)")
        return pats
    return [before + f"{value}" + r"\s*" + unit]


def grounding_limits(action: str, args: dict) -> dict:
    """도구 인자 중 근거 검사를 받아야 하는 한도 숫자만 모은다. draw_chart는 limits 안의 값."""
    source = (args.get("limits") or {}) if action == "draw_chart" else args
    return {k: v for k, v in source.items() if k in LIMIT_UNITS and v is not None}


def check_grounded(action: str, args: dict, retrieved_texts: list[str]) -> list[str]:
    """판정 도구에 넘긴 한도 숫자가 이번 실행에서 search_rules가 돌려준 청크 안에 있는지 확인한다.

    입력: action, args — 도구와 인자, retrieved_texts — 이번 실행에서 검색된 청크 원문 목록
    반환: 근거를 찾지 못한 한도 목록 (예: ["cabin_max_kg=10"]). 빈 목록이면 통과
    """
    corpus = "\n".join(retrieved_texts)
    missing = []
    for key, value in grounding_limits(action, args).items():
        if not any(re.search(p, corpus) for p in _limit_patterns(key, value)):
            missing.append(f"{key}={value}")
    return missing


NUMBER_IN_ANSWER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(g|원|Wh)")
ANY_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _to_float(text: str) -> float:
    return float(text.replace(",", ""))


def _proposed_moves(fixes: list, traveler_id: str | None) -> set[str]:
    """고칠 방법 중 「위탁」이 들어간 문장에 나온 기내 물품(위탁으로 옮길 수 있는 것)의 이름을 찾는다.

    이름은 짐 목록 이름 그대로 또는 괄호 앞부분(「스킨(150ml 용기)」 → 「스킨」)으로 찾는다.
    """
    if not traveler_id:
        return set()
    items = tools.load_items()
    cabin = items[(items["traveler_id"] == traveler_id) & items["bag"].isin(tools.CABIN_BAGS)
                  & ~items["category"].isin(tools.NOT_MOVABLE_TO_CHECKED)]
    proposed = set()
    for fix in fixes:
        fix = str(fix)
        if "위탁" not in fix:
            continue
        for name in cabin["item"]:
            if name in fix or name.split("(")[0].strip() in fix:
                proposed.add(name)
    return proposed


# 「두고 가기」를 뜻하는 말. 시나리오 3 실제 실행에서 「짐에서 제외합니다」가 빠져나가 「제외」 · 「포기」 · 「가져가지」를 더함
LEAVE_WORDS = ("두고", "빼", "제거", "버리", "놓고", "제외", "포기", "가져가지")


def _proposed_removals(fixes: list, traveler_id: str | None) -> set[str]:
    """고칠 방법 중 「두고 가기 · 빼기」 문장에 나온 위탁 가방 물품의 이름을 찾는다.

    위탁 물품을 빼면 위탁 무게와 초과 요금이 바뀌므로, 바뀐 숫자를 remove로 다시 계산해 알려야 한다.
    (기내 물품을 빼는 제안은 요금이 바뀌지 않으므로 대상이 아니다.)
    """
    if not traveler_id:
        return set()
    items = tools.load_items()
    checked = items[(items["traveler_id"] == traveler_id) & (items["bag"] == tools.CHECKED_BAG)]
    proposed = set()
    for fix in fixes:
        fix = str(fix)
        if not any(w in fix for w in LEAVE_WORDS):
            continue
        for name in checked["item"]:
            if name in fix or name.split("(")[0].strip() in fix:
                proposed.add(name)
    return proposed


# ① 짐에 대한 판정은 도구 계산이 있어야 한다. 「판단 불가」만 도구 없이 낼 수 있다.
NEEDS_JUDGE_TOOL = ("가능", "불가", "조치 필요")


def validate_final(answer: dict, steps: list[dict], traveler_id: str | None = None) -> str | None:
    """최종 답을 코드로 검증한다.

    입력: answer — LLM의 final_answer 안의 answer, steps — 지금까지의 단계 기록,
          traveler_id — 선택한 여행자 (고칠 방법의 물품 이름을 찾을 때 씀)
    반환: 문제가 없으면 None, 있으면 돌려보낼 이유
    검사:
        - verdict가 네 값 중 하나인가, 판단 불가가 아니면 근거(sources)가 있는가
        - sources의 문서 · 조항이 이번 실행에서 실제로 검색된 것인가
        - ① verdict가 「가능 · 불가 · 조치 필요」인데 판정 도구를 실행한 적이 없으면 돌려보낸다
             (처음에는 「가능」만 검사했으나, 시나리오 3에서 도구 없이 「불가, 기내로 들고 타라」는 틀린 답이 통과해 넓힘)
        - ② 답에 나온 g · 원 · Wh 숫자가 numbers_from 단계의 도구 결과(인자 포함)에 있는가
        - ③ 고칠 방법에서 기내 물품을 위탁으로 옮기라고 했으면, check_weights의 move_to_checked로
             그 물품을 옮겨 다시 계산한 단계가 있는가
        - ④ 고칠 방법에서 위탁 가방의 물품을 두고 가라고 했으면, check_weights의 remove로
             그 물품을 빼고 다시 계산한 단계가 있는가 (위탁 무게 · 초과 요금이 바뀌므로)
    """
    if not isinstance(answer, dict):
        return "answer는 JSON 객체여야 합니다"
    verdict = answer.get("verdict")
    if verdict not in VERDICTS:
        return f"verdict는 {', '.join(VERDICTS)} 중 하나여야 합니다"

    executed = [s for s in steps if s.get("verdict") == "실행"]
    sources = answer.get("sources") or []
    if verdict != "판단 불가" and not sources:
        return "근거 문서와 조항(sources)을 적으세요"
    searched = {(c["doc"], c["location"]) for s in executed if s["action"] == "search_rules"
                for c in s.get("result") or []}
    for src in sources:
        if not isinstance(src, dict) or (src.get("doc"), src.get("location")) not in searched:
            return f"이번에 검색하지 않은 근거입니다: {src}"

    if verdict in NEEDS_JUDGE_TOOL and not any(s["action"] in JUDGE_TOOLS for s in executed):
        return (f"판정 도구(check_weights · check_batteries · check_cabin_items)를 실행하지 않고 「{verdict}」라고 "
                "답할 수 없습니다. 여행자의 짐을 도구로 계산한 뒤 답하세요")

    proposed = _proposed_moves(answer.get("fixes") or [], traveler_id)
    if proposed:
        moved = {m for s in executed if s["action"] == "check_weights" for m in s["result"].get("moved", [])}
        not_checked = sorted(proposed - moved)
        if not_checked:
            return ("위탁으로 옮기라고 제안한 물품을 check_weights의 move_to_checked로 옮겨 다시 계산하지 않았습니다: "
                    f"{', '.join(not_checked)}. 다시 계산한 뒤 그 결과 숫자로 답하세요")

    left = _proposed_removals(answer.get("fixes") or [], traveler_id)
    if left:
        removed = {m for s in executed if s["action"] == "check_weights" for m in s["result"].get("removed", [])}
        not_checked = sorted(left - removed)
        if not_checked:
            return ("위탁 가방에서 두고 가라고 제안한 물품을 check_weights의 remove로 빼고 다시 계산하지 않았습니다: "
                    f"{', '.join(not_checked)}. 뺀 뒤의 위탁 무게와 초과 요금을 계산해 답에 쓰세요")

    text = " ".join([str(answer.get("summary", ""))] + [str(f) for f in answer.get("fixes") or []])
    cited = NUMBER_IN_ANSWER.findall(text)
    if cited:
        by_id = {f"step_{s['step']}": s for s in executed}
        refs = answer.get("numbers_from") or []
        allowed = set()
        for ref in refs:
            step = by_id.get(ref)
            if step is None:
                return f"numbers_from의 {ref}는 실행된 단계가 아닙니다"
            blob = json.dumps({"args": step.get("args"), "result": step.get("result")},
                              ensure_ascii=False, default=str)
            allowed |= {_to_float(n) for n in ANY_NUMBER.findall(blob)}
        for number, unit in cited:
            if _to_float(number) not in allowed:
                return f"답의 숫자 {number}{unit}가 numbers_from 단계의 도구 결과에 없습니다"
    return None
