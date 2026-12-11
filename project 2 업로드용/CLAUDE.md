@AGENTS.md
@SPEC.md

# 코딩 도구 작업 규칙 (이 프로젝트 전용)
- 한 번에 한 단계만 만든다. 단계: check_weights · check_batteries · check_cabin_items → search_rules(RAG) → draw_chart → agent · harness → app.py.
- 코드를 쓰기 전에 어떤 파일을 만들지 두세 줄로 먼저 알려 준다.
- 각 단계가 끝나면 pytest를 실행해 결과를 그대로 보여 준다. 실패를 숨기거나 기대값을 코드에 맞춰 바꾸지 않는다.
- 숫자의 기준은 AGENTS.md의 정수 계산 규칙과 SPEC.md 8장의 기대값이다. 기대값과 다르면 코드를 고친다.
- 에이전트 프레임워크(LangChain 등)는 쓰지 않는다. LLM 호출은 google-genai만 쓴다.
- API 키는 코드에 쓰지 않는다. st.secrets["GEMINI_API_KEY"]로만 읽는다. .streamlit/secrets.toml은 읽거나 출력하지 않는다.
- 실제 이름, 여권 번호, 항공권 정보 같은 개인정보는 만들지도 쓰지도 않는다.
