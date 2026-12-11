"""기내 짐 판단 에이전트 — Streamlit 화면 (SPEC.md 1장).

읽기 전용 앱이다. 짐 목록을 저장 · 수정하거나, 신청 · 결제 · 발송하는 기능은 없다.
API 키는 st.secrets["GEMINI_API_KEY"]로만 읽는다.
"""
import json

import pandas as pd
import streamlit as st

import agent
import tools

NOTICE = ("AI가 생성한 답이며 틀릴 수 있습니다. 항공사는 가상이며, "
          "실제 탑승 전 이용하는 항공사의 규정을 확인하세요.")
EXAMPLES = ["기내 가방 무게 괜찮아?",
            "보조배터리랑 화장품 둘 다 기내에 들고 타도 돼?",
            "위탁 짐 추가 요금 얼마야?"]
VERDICT_ICON = {"실행": "✅", "차단": "⛔", "입력 오류": "⚠️", "오류": "❗", "형식 오류": "❗",
                "돌려보냄": "↩️", "되묻기": "❓", "답변": "🏁"}
STEP_TEXT_MAX = 400


# ---------- 화면에 쓰는 표 만들기 (계산은 하지 않고 도구 결과를 옮겨 적기만 한다) ----------

def items_table(traveler_id: str) -> pd.DataFrame:
    """사이드바 짐 목록 표. 빈칸은 「정보 없음」으로 보여 준다(해당 없는 칸은 비워 둔다)."""
    df = tools.load_items()
    df = df[df["traveler_id"] == traveler_id]

    def show(row, col, category):
        if row["category"] != category:
            return ""
        return "정보 없음" if pd.isna(row[col]) else f"{int(row[col]):,}"

    return pd.DataFrame({
        "가방": df["bag"],
        "분류": df["category"],
        "물품": df["item"],
        "무게(g)": df["weight_g"].map(lambda v: f"{int(v):,}"),
        "용량(ml)": [show(r, "volume_ml", "액체") for _, r in df.iterrows()],
        "mAh": [show(r, "mah", "보조배터리") for _, r in df.iterrows()],
        "전압(mV)": [show(r, "voltage_mv", "보조배터리") for _, r in df.iterrows()],
    }).reset_index(drop=True)


def _last_result(steps: list[dict], action: str):
    for s in reversed(steps):
        if s["action"] == action and s["verdict"] == "실행":
            return s
    return None


def verdict_rows(steps: list[dict]) -> pd.DataFrame:
    """이번 실행에서 판정 도구가 돌려준 결과를 물품별 판정 표로 옮긴다. 판정 도구를 안 썼으면 빈 표."""
    rows = []
    weight_steps = [s for s in steps if s["action"] == "check_weights" and s["verdict"] == "실행"]
    current = next((s for s in weight_steps if not s["result"]["moved"] and not s["result"]["removed"]), None)
    changed = next((s for s in reversed(weight_steps) if s["result"]["moved"] or s["result"]["removed"]), None)
    for label, w in (("무게", current), ("바꾼 뒤 무게", changed)):
        if not w:
            continue
        cab, chk = w["result"]["cabin"], w["result"]["checked"]
        if label != "무게":
            changes = [f"{m} → 위탁" for m in w["result"]["moved"]] + [f"{m} 빼기" for m in w["result"]["removed"]]
            rows.append([label, ", ".join(changes), "", "아래 두 줄은 이렇게 바꾼 뒤의 값"])
        rows.append([label, "기내 (휴대 + 개인)", f"{cab['total_g']:,}g / 한도 {cab['limit_g']:,}g",
                     "통과" if cab["ok"] else f"{cab['over_g']:,}g 초과"])
        rows.append([label, "위탁", f"{chk['total_g']:,}g / 한도 {chk['limit_g']:,}g",
                     "통과" if chk["over_g"] == 0 else f"{chk['over_g']:,}g 초과 · 요금 {chk['fee']:,}원"])
        for r in w["result"]["rejected"]:
            rows.append(["옮기기", r["item"], "", r["reason"]])
    b = _last_result(steps, "check_batteries")
    if b:
        for bat in b["result"]["batteries"]:
            value = "정보 없음" if bat["wh"] is None else f"{bat['wh']:.1f}Wh"
            status = bat["status"] + (" · 위탁에 있음(위탁 불가)" if bat["in_checked"] else "")
            rows.append(["보조배터리", f"{bat['item']} ({bat['bag']})", value, status])
        over = b["result"]["count_over"]
        rows.append(["보조배터리", "개수", f"{b['result']['count']}개 / 한도 {b['args']['max_count']}개",
                     "통과" if over == 0 else f"{over}개 초과"])
    c = _last_result(steps, "check_cabin_items")
    if c:
        liq, lt = c["result"]["liquids"], c["result"]["lighters"]
        for o in liq["over_items"]:
            rows.append(["액체", o["item"], f"{o['volume_ml']}ml", f"기내 불가 ({c['args']['max_ml']}ml 초과) → 위탁으로"])
        for name in liq["unknown_items"]:
            rows.append(["액체", name, "정보 없음", "정보 없음 (용기 용량 확인 필요)"])
        rows.append(["액체", "통과 용기 합계", f"{liq['ok_total_ml']}ml", "통과" if liq["total_ok"] else "합계 초과"])
        for item in lt["in_bag"]:
            rows.append(["라이터", f"{item['item']} ({item['bag']})", "", "위반 · 몸에 지녀야 함"])
        if lt["count"] > c["args"]["lighter_max"]:
            rows.append(["라이터", "개수", f"{lt['count']}개", "개수 초과"])
    return pd.DataFrame(rows, columns=["구분", "물품", "값", "판정"])


# ---------- 화면 ----------

def get_llm():
    """st.secrets에서 키를 읽어 Gemini LLM을 만든다. 키가 없으면 None."""
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None
    model = st.secrets.get("GEMINI_MODEL", agent.DEFAULT_MODEL)
    return agent.make_gemini_llm(api_key, model)


def ask(question: str):
    st.session_state["question"] = question
    st.session_state["run"] = True


def show_steps(steps: list[dict]):
    st.subheader("단계 기록")
    for s in steps:
        icon = VERDICT_ICON.get(s["verdict"], "•")
        with st.container(border=True):
            st.markdown(f"**{s['step']}단계 · {icon} {s['verdict']}** — `{s['action'] or '없음'}`")
            if s["thought"]:
                st.markdown(f"생각: {s['thought']}")
            if s["args"] and s["action"] not in ("final_answer",):
                st.code(json.dumps(s["args"], ensure_ascii=False), language="json")
            obs = s["observation"]
            if s["action"] == "search_rules" and s["result"]:
                obs = " / ".join(f"{c['doc']} {c['location']} (유사도 {c['score']})" for c in s["result"])
            if obs and s["action"] != "final_answer":
                st.caption("관찰: " + (obs if len(obs) <= STEP_TEXT_MAX else obs[:STEP_TEXT_MAX] + " …"))
            if s.get("raw"):
                st.caption("LLM이 보낸 원문:")
                st.code(s["raw"], language=None)


def show_result(result: dict):
    st.subheader("결과")
    if result["status"] == "되묻기":
        st.info(f"❓ 추가 정보가 필요합니다: {result['question']}")
    elif result["status"] != "완료":
        st.error(f"{result['status']}: {result['message']}")

    final = result["final"]
    if final:
        verdict = final.get("verdict", "")
        box = {"가능": st.success, "조치 필요": st.warning, "불가": st.error}.get(verdict, st.info)
        box(f"**최종 판정: {verdict}**\n\n{final.get('summary', '')}")

    table = verdict_rows(result["steps"])
    if not table.empty:
        st.markdown("**물품별 판정**")
        st.dataframe(table, hide_index=True, width="stretch")

    for chart in result["charts"]:
        st.pyplot(chart["figure"])

    if final:
        if final.get("sources"):
            st.markdown("**근거**")
            for src in final["sources"]:
                st.markdown(f"- {src.get('doc')} {src.get('location')}")
        if final.get("fixes"):
            st.markdown("**고칠 방법**")
            for fix in final["fixes"]:
                st.markdown(f"- {fix}")
    st.caption(NOTICE)


def main():
    st.set_page_config(page_title="기내 짐 판단 에이전트", page_icon="🧳", layout="wide")

    travelers = tools.load_travelers()
    with st.sidebar:
        st.header("여행자 (가상 데이터)")
        traveler_id = st.selectbox("여행자", travelers["traveler_id"].tolist(), key="traveler")
        info = travelers.set_index("traveler_id").loc[traveler_id]
        st.caption(f"{info['trip']} · {info['seat_class']}")
        st.dataframe(items_table(traveler_id), hide_index=True, width="stretch")
        st.warning(NOTICE)

    if st.session_state.get("result_for") not in (None, traveler_id):  # 여행자를 바꾸면 지난 결과를 지운다
        st.session_state.pop("result", None)

    st.title("🧳 기내 짐 판단 에이전트")
    st.caption("「이 짐 그대로 비행기 타도 돼?」 — 항공 보안 규정과 항공사 안내를 검색하고 짐을 계산해 판단합니다.")

    st.text_input("질문", key="question", placeholder="예: 보조배터리 몇 개까지 가져갈 수 있어?")
    cols = st.columns(len(EXAMPLES) + 1)
    for col, example in zip(cols, EXAMPLES):
        col.button(example, on_click=ask, args=(example,), width="stretch")
    cols[-1].button("질문하기", type="primary", on_click=lambda: st.session_state.update(run=True),
                    width="stretch")

    if st.session_state.pop("run", False):
        question = st.session_state.get("question", "").strip()
        llm = get_llm()
        if not question:
            st.warning("질문을 입력하세요.")
        elif llm is None:
            st.error("API 키가 설정되지 않았습니다. .streamlit/secrets.toml(배포 시 Streamlit Secrets)에 "
                     "GEMINI_API_KEY를 넣어 주세요.")
        else:
            with st.spinner("규정을 검색하고 짐을 계산하는 중…"):
                st.session_state["result"] = agent.run_agent(question, traveler_id, llm)
                st.session_state["result_for"] = traveler_id

    result = st.session_state.get("result")
    if result:
        show_steps(result["steps"])
        show_result(result)


if __name__ == "__main__":  # streamlit run app.py로 실행할 때 화면을 그린다 (테스트에서 import할 때는 그리지 않음)
    main()
