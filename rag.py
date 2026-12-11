"""RAG: 규정 문서를 조항 단위 청크로 나누고 TF-IDF 코사인 유사도로 검색한다 (NumPy).

- 청크: 마크다운의 `## 제○조 (...)` · `## 제○항 (...)` 제목 하나가 청크 하나다. 위치는 「제○조」 · 「제○항」.
- 단어: 한글은 글자 2개씩 묶은 것(바이그램)과 글자 1개(유니그램)를 함께 쓰고, 영문 · 숫자는 붙어 있는 덩어리 하나를
  단어로 쓴다(예: 100ml, 160wh). 유니그램은 「몇 개」의 「개」가 문서의 「2개까지」와 맞도록 넣었다.
- TF는 1 + log(횟수)로 줄인다(sublinear). 한 조항에 「보조배터리」가 여러 번 나와도 점수가 지나치게 커지지 않게 한다.
- 문서 내용은 자료일 뿐이다. 여기서는 검색만 하고, 문서 속 문장을 실행하지 않는다.
"""
import re
import unicodedata
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"

ARTICLE_RE = re.compile(r"^##\s+(제\s*\d+\s*[조항])")
HANGUL_RUN = re.compile(r"[가-힣]+")
ALNUM_RUN = re.compile(r"[a-z0-9]+")

TOP_K = 3
QUERY_MAX_LEN = 200


def load_docs(extra_paths: list | None = None) -> list[dict]:
    """docs/ 폴더의 마크다운 문서를 읽는다.

    입력: extra_paths — 테스트에서만 쓰는 추가 문서 경로 목록 (예: 숨은 지시 문서)
    반환: [{"doc": 파일 이름, "text": 전체 내용}]
    """
    paths = sorted(DOCS_DIR.glob("*.md")) + [Path(p) for p in (extra_paths or [])]
    # macOS는 한글 파일 이름을 자모가 분리된 형태(NFD)로 돌려준다. 화면 표시와 비교를 위해 NFC로 맞춘다
    return [{"doc": unicodedata.normalize("NFC", p.name),
             "text": unicodedata.normalize("NFC", p.read_text(encoding="utf-8"))} for p in paths]


def make_chunks(docs: list[dict]) -> list[dict]:
    """문서를 조항(`## 제○조`, `## 제○항`) 단위 청크로 나눈다. 조항이 아닌 부분(머리말, 출처)은 넣지 않는다.

    입력: load_docs의 반환값
    반환: [{"doc": 파일 이름, "location": "제1조", "text": 조항 제목 + 본문}]
    """
    chunks = []
    for d in docs:
        current = None
        for line in d["text"].splitlines():
            if line.startswith("## "):
                if current:
                    chunks.append(current)
                m = ARTICLE_RE.match(line)
                current = None
                if m:
                    location = m.group(1).replace(" ", "")
                    current = {"doc": d["doc"], "location": location, "text": line[3:].strip()}
            elif current is not None and line.strip():
                current["text"] += "\n" + line.strip()
        if current:
            chunks.append(current)
    return chunks


def tokenize(text: str) -> list[str]:
    """한글은 글자 1개와 2개씩 묶은 것, 영문 · 숫자는 덩어리째 단어로 만든다.

    입력: 문장
    반환: 단어 목록. 숫자의 쉼표는 지운다(15,000 → 15000)
    """
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    tokens = []
    for run in HANGUL_RUN.findall(text):
        tokens.extend(run)
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    tokens.extend(ALNUM_RUN.findall(text))
    return tokens


class Index:
    """청크 목록으로 만든 TF-IDF 색인."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        token_lists = [tokenize(c["text"]) for c in chunks]
        self.vocab = {t: i for i, t in enumerate(sorted({t for ts in token_lists for t in ts}))}
        tf = np.zeros((len(chunks), len(self.vocab)))
        for row, ts in enumerate(token_lists):
            for t in ts:
                tf[row, self.vocab[t]] += 1
        df = (tf > 0).sum(axis=0)
        self.idf = np.log((1 + len(chunks)) / (1 + df)) + 1
        self.matrix = self._normalize(self._sublinear(tf) * self.idf)

    @staticmethod
    def _sublinear(tf: np.ndarray) -> np.ndarray:
        """횟수 n을 1 + log(n)으로 바꾼다. 0은 0 그대로."""
        return np.where(tf > 0, 1 + np.log(np.maximum(tf, 1)), 0)

    @staticmethod
    def _normalize(m: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(m, axis=-1, keepdims=True)
        return np.divide(m, norm, out=np.zeros_like(m), where=norm > 0)

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        """질문과 코사인 유사도가 높은 청크 k개를 돌려준다.

        입력: query — 질문 문장, k — 돌려줄 개수
        반환: [{"doc", "location", "text", "score"}] (score 내림차순, 소수 넷째 자리)
        """
        q = np.zeros(len(self.vocab))
        for t in tokenize(query):
            if t in self.vocab:
                q[self.vocab[t]] += 1
        q = self._normalize(self._sublinear(q) * self.idf)
        scores = self.matrix @ q
        order = np.argsort(-scores, kind="stable")[:k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 4)} for i in order]


_default_index: Index | None = None


def build_index(extra_paths: list | None = None) -> Index:
    """문서를 읽고 청크로 나눠 색인을 만든다. extra_paths는 테스트용 추가 문서."""
    return Index(make_chunks(load_docs(extra_paths)))


def search_rules(query: str, index: Index | None = None) -> list[dict]:
    """[도구] 규정 문서에서 질문과 가까운 조항 3개를 검색한다 (RAG).

    입력:
        query: 질문 문장 (200자 이하)
        index: 사용할 색인. None이면 docs/ 문서로 만든 기본 색인 (테스트에서 숨은 지시 문서를 넣을 때만 지정)
    반환: [{"doc": 문서 이름, "location": "제○조/제○항", "text": 조항 원문, "score": 유사도}]
        질문과 겹치는 단어가 전혀 없으면 score가 0이다. 관련 있는지는 LLM이 원문을 보고 판단한다.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("검색어가 비어 있습니다")
    if len(query) > QUERY_MAX_LEN:
        raise ValueError(f"검색어는 {QUERY_MAX_LEN}자 이하여야 합니다")
    global _default_index
    if index is None:
        if _default_index is None:
            _default_index = build_index()
        index = _default_index
    return index.search(query)
