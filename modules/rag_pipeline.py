"""RAG 파이프라인 영역.

수집:   프롬프트1(검색어 추출) → 위키 후보 검색 → 프롬프트2(후보 선별) → 본문 수집 → 청킹 → sanrio_wiki 색인
그래프: retrieve 노드(수집 + 근거 검색/병합) → generate 노드(프롬프트3, 근거 기반 답변)  [LangGraph]
"""
import html
import json
import logging
import os
import re
import time
from typing import TypedDict

import requests
import wikipedia
from langgraph.graph import END, StateGraph

from modules import config
from modules.clients import MissingKeyError, ask_llm, parse_json_list
from modules.data_loader import (
    char_id,
    char_name,
    get_aliases,
    get_character,
    make_character_text,
    official_url,
)
from modules.vector_store import (
    get_meta_doc,
    get_wiki_store,
    index_wiki_page,
    wiki_page_indexed,
)

log = logging.getLogger(__name__)

# 위키백과가 요구하는 식별 정보(UA) 설정 (NF2006)
wikipedia.set_lang("ko")
wikipedia.set_user_agent(config.WIKI_USER_AGENT)


# -------------------------------------------------------------------
# 수집 캐시: 이미 수집한 검색어는 다시 수집하지 않는다 (NF2002, F2004)
# -------------------------------------------------------------------
def _load_cache() -> dict:
    try:
        with open(config.COLLECTED_CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _is_collected(cid: str, query: str) -> bool:
    return query in _load_cache().get(cid, [])


def _mark_collected(cid: str, queries: list[str]) -> None:
    cache = _load_cache()
    done = cache.setdefault(cid, [])
    for q in queries:
        if q not in done:
            done.append(q)
    os.makedirs(os.path.dirname(config.COLLECTED_CACHE_FILE), exist_ok=True)
    with open(config.COLLECTED_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


# -------------------------------------------------------------------
# 프롬프트 3개
# -------------------------------------------------------------------
def _keyword_prompt(item: str, question: str) -> str:  # 프롬프트 1: 검색어 추출
    return f"""당신은 산리오 캐릭터 도감의 전문 큐레이터입니다.
사용자가 선택한 캐릭터와 질문을 보고, 위키백과에서 추가로 찾아볼 검색어를 뽑아주세요.
- 캐릭터 이름 자체는 따로 검색하므로 제외하고, 질문에 답하는 데 필요한 주제(세계관, 친구 캐릭터, 작품, 소속 등)만 뽑으세요.
- '성격', '특징' 같은 일반 단어 하나만으로 된 검색어는 만들지 마세요.
- 최대 {config.MAX_KEYWORDS}개. 다른 설명 없이 JSON 문자열 배열만 출력하세요. 예: ["시나몬 카페", "마이멜로디"]

[선택한 캐릭터] {item}
[질문] {question}
"""


def _select_prompt(item: str, question: str, candidates: list[dict]) -> str:  # 프롬프트 2: 후보 선별
    lines = "\n".join(
        f"{i}. {c['title']} — {c['snippet']}" for i, c in enumerate(candidates)
    )
    return f"""당신은 산리오 캐릭터 도감의 전문 큐레이터입니다.
아래는 위키백과 검색 후보 문서(제목 — 요약)입니다. '{item}'에 대한 질문에 근거로 쓸 문서만 고르세요.
- 산리오 캐릭터/작품/세계관과 관련 없는 동음이의어 문서(일반 명사, 인물, 지명 등)는 제외하세요.
- 최대 {config.MAX_SELECTED_DOCS}개. 후보 번호만 담은 JSON 배열로만 출력하세요. 예: [0, 2]. 해당하는 문서가 없으면 [].

[질문] {question}
[후보]
{lines}
"""


def _answer_prompt(item: str, question: str, sources: list[dict]) -> str:  # 프롬프트 3: 답변 생성
    context = "\n\n".join(
        f"[근거 {i}] ({s['type']}) {s['title']}\n{s['text']}"
        for i, s in enumerate(sources, start=1)
    )
    return f"""
당신은 산리오 캐릭터 전문 큐레이터입니다. 아래 [문서]에 있는 내용들을 골고루 참고하여 친절하고 풍부하게 답변한다.
문서에 없으면 '문서에서 확인되지 않습니다.'라고 답한다. 제공된 근거 문서에 명시적으로 드러나지 않는 인과관계나 추측을 임의로 연결하여 지어내지 않는다.
답변을 시작할 때 캐릭터의 기본 프로필이나 데뷔 연도 등의 불필요한 서론을 반복해서 출력하지 마세요.
사용자의 질문에 대한 핵심 내용과 근거 분석부터 곧바로 답변을 시작하세요.

[작성 지침]
- 기본 프로필(메타데이터)과 외부 위키 지식에 있는 내용을 함께 조합하여 상세히 설명해주세요.
- 답변에서 활용한 주장이나 사실 뒤에는 반드시 [근거 N], [근거 M] 형태로 출처 번호를 여러 개 명시해주세요.

[문서]
{context}

[선택된 캐릭터]
{item}

[사용자 질문]
{question}
"""


# -------------------------------------------------------------------
# 외부 호출 (재시도 + 호출 간격)  (NF2006)
# -------------------------------------------------------------------
def _wiki_search(query: str):
    """위키백과 검색. 성공하면 후보 리스트(비어 있을 수 있음), 호출이 실패하면 None."""
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": config.WIKI_CANDIDATES_PER_QUERY,
        "format": "json",
        "utf8": 1,
    }
    headers = {"User-Agent": config.WIKI_USER_AGENT}
    for attempt in range(1, config.API_MAX_RETRIES + 1):
        try:
            time.sleep(config.API_CALL_INTERVAL)
            r = requests.get(config.WIKI_API_URL, params=params, headers=headers, timeout=10)
            r.raise_for_status()
            hits = r.json().get("query", {}).get("search", [])
            return [
                {
                    "title": h["title"],
                    "pageid": h["pageid"],
                    "snippet": html.unescape(re.sub(r"<[^>]+>", "", h.get("snippet", ""))),
                }
                for h in hits
            ]
        except Exception as e:
            log.warning("위키 검색 실패(%s) %d/%d: %s", query, attempt, config.API_MAX_RETRIES, e)
            time.sleep(0.5 * 2**attempt)
    return None


def _fetch_page(title: str):
    for attempt in range(1, config.API_MAX_RETRIES + 1):
        try:
            time.sleep(config.API_CALL_INTERVAL)
            return wikipedia.page(title, auto_suggest=False)
        except (wikipedia.DisambiguationError, wikipedia.PageError):
            return None
        except Exception as e:
            log.warning("위키 문서 수집 실패(%s) %d/%d: %s", title, attempt, config.API_MAX_RETRIES, e)
            time.sleep(0.5 * 2**attempt)
    return None


# -------------------------------------------------------------------
# 수집 단계 (F2003 ~ F2005)
# -------------------------------------------------------------------
def extract_keywords(item: str, question: str) -> list[str]:
    """프롬프트1: 항목+질문에서 외부 검색어를 JSON 배열로 받아 파싱한다."""
    try:
        raw = ask_llm(_keyword_prompt(item, question))
    except MissingKeyError:
        raise
    except Exception:
        log.exception("검색어 추출 실패")
        return []
    keywords = []
    for k in parse_json_list(raw):
        if isinstance(k, str):
            k = k.strip()
            if k and k != item and k not in config.GENERIC_BLACKLIST and k not in keywords:
                keywords.append(k)
    keywords = keywords[: config.MAX_KEYWORDS]
    log.info("[프롬프트1] 추출된 검색어: %s", keywords)
    return keywords


def _select_candidates(item: str, question: str, candidates: list[dict]) -> list[dict]:
    try:
        raw = ask_llm(_select_prompt(item, question, candidates))
    except MissingKeyError:
        raise
    except Exception:
        log.exception("후보 선별 실패")
        return []
    idxs = []
    for i in parse_json_list(raw):
        if isinstance(i, int) and 0 <= i < len(candidates) and i not in idxs:
            idxs.append(i)
    return [candidates[i] for i in idxs[: config.MAX_SELECTED_DOCS]]


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _is_own_doc(cand: dict, name: str, aliases: list[str]) -> bool:
    """캐릭터 본인을 다룬 문서인가. 제목이 이름과 같거나 '이름(동음이의어 구분)' 형태일 때만 본인 문서.

    '헬로키티 살인 사건'처럼 이름이 제목에 '포함'만 된 문서는 본인 문서가 아니므로 프롬프트2 선별을 거친다.
    별칭(예: '시나몬')은 동음이의어(향신료 등)일 수 있어서, 요약에 산리오/캐릭터 언급이 있을 때만 인정한다.
    띄어쓰기 차이('헬로 키티')는 무시한다.
    """
    title = _squash(cand["title"])

    def same(n: str) -> bool:
        n = _squash(n)
        return title == n or title.startswith(n + "(")

    if same(name):
        return True
    snippet = cand["snippet"].lower()
    related = any(w in snippet for w in ("산리오", "sanrio", "캐릭터"))
    return related and any(same(a) for a in aliases)


def collect_wiki(char: dict, question: str, keywords: list[str]) -> int:
    """위키 문서를 모아 색인한다. 새로 색인된 청크 수를 돌려준다.

    - 캐릭터 본인 문서(제목에 이름/별칭 포함)는 선별 프롬프트를 거치지 않고 항상 색인한다. (F2003/F2004)
    - 이미 수집한 검색어와 이미 색인된 문서는 건너뛴다. (NF2002)
    """
    cid, name = char_id(char), char_name(char)
    aliases = get_aliases(char)
    own_queries = ([name] + aliases)[:3]
    queries = [(q, True) for q in own_queries] + [(k, False) for k in keywords]

    candidates: dict = {}
    searched: list[str] = []
    for query, own in queries:
        if _is_collected(cid, query):
            log.info("[캐시] 이미 수집한 검색어라 건너뜀: %s", query)
            continue
        hits = _wiki_search(query)
        if hits is None:  # 호출 실패 → 캐시에 남기지 않아 다음에 재시도
            continue
        searched.append(query)
        for h in hits:
            c = candidates.setdefault(h["pageid"], {**h, "own": False})
            if own and _is_own_doc(h, name, aliases):
                c["own"] = True

    fresh = [c for c in candidates.values() if not wiki_page_indexed(cid, c["pageid"])]
    own_docs = [c for c in fresh if c["own"]]
    forced = own_docs[: config.MAX_OWN_DOCS]
    rest = [c for c in fresh if c not in forced]
    chosen = _select_candidates(name, question, rest) if rest else []
    dropped = [c["title"] for c in rest if c not in chosen]
    log.info(
        "[후보 선별] 본인 문서(무조건 색인): %s | 프롬프트2 선별: %s | 제외: %s",
        [c["title"] for c in forced], [c["title"] for c in chosen], dropped,
    )

    added, failed = 0, False
    for c in forced + chosen:
        page = _fetch_page(c["title"])
        if page is None:
            failed = True
            continue
        added += index_wiki_page(char, page.title, page.url, page.pageid, page.content)

    if not failed:
        _mark_collected(cid, searched)
    return added


# -------------------------------------------------------------------
# 근거 검색 + 병합 (F2006)
# -------------------------------------------------------------------
def _search_wiki_sources(cid: str, query: str) -> list[dict]:
    store = get_wiki_store()
    flt = {"char_id": cid}  # 이 캐릭터의 문서로만 범위를 좁힌다
    if config.USE_MMR:  # F2014: 후보를 넉넉히 가져와 다양성 기준으로 선별
        docs = store.max_marginal_relevance_search(
            query, k=config.WIKI_TOP_K, fetch_k=config.MMR_FETCH_K, filter=flt
        )
    else:
        docs = store.similarity_search(query, k=config.WIKI_TOP_K, filter=flt)
    return [
        {
            "title": f"{d.metadata.get('title', '위키백과')} · 위키백과",
            "url": d.metadata.get("url", ""),
            "text": d.page_content,
            "type": "위키백과",
        }
        for d in docs
    ]


def retrieve_sources(item: str, question: str) -> dict:
    """수집(필요 시) → 근거 목록 구성. 근거는 [메타데이터 1건] + [위키 청크 Top-k], 중복 제거."""
    char = get_character(item)
    if char is None:
        return {"keywords": [], "sources": [], "notice": "도감에 없는 캐릭터예요."}

    notices: list[str] = []
    cid = char_id(char)

    keywords = extract_keywords(item, question)
    try:
        collect_wiki(char, question, keywords)
    except MissingKeyError:
        raise
    except Exception:
        log.exception("위키 수집 실패")
        notices.append("위키 문서 수집에 문제가 있어 일부 근거가 빠졌을 수 있어요.")

    sources: list[dict] = []

    # 1) 선택한 캐릭터의 메타데이터는 검색 없이 항상 포함
    meta = get_meta_doc(cid)
    if meta:
        meta_text = meta[0]
    else:
        meta_text = make_character_text(char)
        notices.append("메타데이터 색인이 없어 원본 JSON으로 대체했어요. `python -m modules.vector_store`로 색인해 주세요.")
    sources.append(
        {
            "title": f"{item} · 기본 프로필 메타데이터",
            "url": official_url(char),
            "text": meta_text,
            "type": "메타데이터",
        }
    )

    # 2) 위키 청크는 질문과의 의미 유사도로 검색
    try:
        seen = {meta_text}
        for s in _search_wiki_sources(cid, f"{item} {question}"):
            if s["text"] not in seen:  # 중복 청크 제거
                seen.add(s["text"])
                sources.append(s)
    except MissingKeyError:
        raise
    except Exception:
        log.exception("위키 근거 검색 실패")
        notices.append("위키 근거를 검색하지 못했어요.")

    if len(sources) == 1:
        notices.append("관련 위키 문서를 찾지 못해 기본 프로필만 근거로 사용했어요.")

    return {"keywords": keywords, "sources": sources, "notice": " ".join(notices)}


# -------------------------------------------------------------------
# LangGraph: retrieve → generate  (F2007)
# -------------------------------------------------------------------
class GraphState(TypedDict, total=False):
    item: str
    question: str
    keywords: list
    sources: list
    notice: str
    answer: str


def retrieve_node(state: GraphState) -> GraphState:
    result = retrieve_sources(state["item"], state["question"])
    return {
        "keywords": result["keywords"],
        "sources": result["sources"],
        "notice": result["notice"],
    }


def generate_node(state: GraphState) -> GraphState:
    prompt = _answer_prompt(state["item"], state["question"], state.get("sources", []))
    try:
        answer = ask_llm(prompt)
    except MissingKeyError:
        raise
    except Exception:
        log.exception("답변 생성 실패")
        answer = ""
    return {"answer": answer}


_workflow = StateGraph(GraphState)
_workflow.add_node("retrieve", retrieve_node)
_workflow.add_node("generate", generate_node)
_workflow.set_entry_point("retrieve")
_workflow.add_edge("retrieve", "generate")
_workflow.add_edge("generate", END)
graph = _workflow.compile()


def stream_rag(item: str, question: str):
    """노드별 결과를 (노드명, 업데이트) 로 흘려보낸다. UI가 진행 상태를 단계별로 보여줄 수 있다. (F2012)"""
    for event in graph.stream(
        {"item": item, "question": question}, stream_mode="updates"
    ):
        for node, update in event.items():
            yield node, update


def run_rag(item: str, question: str) -> dict:
    return graph.invoke({"item": item, "question": question})


if __name__ == "__main__":
    # 사용: python -m modules.rag_pipeline [캐릭터명] [질문]   (검증 4.2/4.3 증빙용: 검색어·선별·캐시 로그가 출력됨)
    import sys

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    item = sys.argv[1] if len(sys.argv) > 1 else "시나모롤"
    question = sys.argv[2] if len(sys.argv) > 2 else f"{item}의 성격은 어때?"
    g = graph.get_graph()
    print("노드:", [n for n in g.nodes])
    print("엣지:", [(e.source, e.target) for e in g.edges])
    result = run_rag(item, question)
    print("\n[답변]\n", result["answer"])
    for i, s in enumerate(result["sources"], 1):
        print(f"[근거 {i}] ({s['type']}) {s['title']} {s['url']}")
        print("    ↳", s["text"][:200].replace("\n", " "))  # 청크 앞부분: 근거에 어떤 내용이 들어갔는지 확인용
