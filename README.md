# 기내 짐 판단 에이전트

「이 짐 그대로 비행기 타도 돼?」라고 물으면, 항공 보안 규정과 항공사 수하물 안내를 검색하고 짐 목록을 계산해서 무게 · 보조배터리 · 액체 · 라이터가 규정에 맞는지, 안 맞으면 어떻게 고치면 되는지 알려 주는 AI 에이전트입니다.

- 앱 주소: https://baggage-agent.streamlit.app
- 코드: https://github.com/wjdrjsdn032607-creator/baggage-agent
- 조 번호: (적기)

## 사용 방법
여행자(T01~T03)를 고르고 아래처럼 물어보세요.
- 기내 가방 무게 괜찮아?
- 보조배터리랑 화장품 둘 다 기내에 들고 타도 돼?
- 위탁 짐 추가 요금 얼마야?

## 내 컴퓨터에서 실행하기
1. 라이브러리 설치: `pip install -r requirements.txt`
2. `.streamlit/secrets.toml`에 `GEMINI_API_KEY = "발급받은 키"`를 적는다 (이 파일은 GitHub에 올리지 않는다)
3. 실행: `streamlit run app.py`
4. 테스트: `pytest` (실제 Gemini 대신 가짜 LLM을 쓰므로 API 키 없이 실행된다)

배포(Streamlit Community Cloud)할 때는 Secrets 칸에 같은 키를 넣는다. `packages.txt`는 차트의 한글 글꼴(fonts-nanum)을 설치한다.

## 데이터와 문서
- `data/`의 여행자와 짐 목록은 조원이 만든 **가상 자료**입니다.
- `docs/구름항공_수하물안내.md`는 **가상 항공사**의 안내문입니다. 무게 한도와 요금은 학습용으로 정한 값입니다.
- `docs/항공보안_반입규정_정리.md`는 정부 발표, 언론 보도, 항공사 공식 안내를 조원이 자기 말로 정리한 문서이며, 출처는 문서 끝에 있습니다.

AI가 생성한 답이며 틀릴 수 있습니다. 실제 탑승 전에는 이용하는 항공사의 규정을 꼭 확인하세요.
