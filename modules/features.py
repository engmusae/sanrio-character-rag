"""서비스 기능 영역.

- 조건 기반 항목 탐색 (F2011)
- 도메인 특화 기능 (F2010): 소울메이트 매칭·리포트, 사실 판정기
"""
import logging
import re

from modules import config
from modules.clients import MissingKeyError, ask_llm, parse_json_list
from modules.data_loader import (
    characters_with_birth_month,
    char_name,
    get_birth_month,
    get_character,
    make_character_text,
)
from modules.rag_pipeline import retrieve_sources
from modules.vector_store import get_meta_store

log = logging.getLogger(__name__)


# -------------------------------------------------------------------
# 조건 기반 탐색 (F2011)
# -------------------------------------------------------------------
def _semantic_candidates(condition: str, k: int) -> list[dict]:
    """메타데이터 색인에서 조건과 의미가 가까운 후보를 찾는다."""
    docs = get_meta_store().similarity_search(condition, k=k)
    candidates, seen = [], set()
    for d in docs:
        name = d.metadata.get("name")
        if name and name not in seen:
            seen.add(name)
            candidates.append({"name": name, "text": d.page_content})
    return candidates


def _select_by_condition(condition: str, candidates: list[dict], max_results: int) -> list[str]:
    """LLM이 후보 중 조건에 실제로 맞는 캐릭터만 순위대로 고른다. 이름 목록을 돌려준다."""
    if not candidates:
        return []
    lines = "\n".join(f"- {c['name']}: {c['text'][:200]}" for c in candidates)
    prompt = f"""당신은 산리오 캐릭터 도감의 전문 큐레이터입니다.
사용자의 조건에 실제로 부합하는 캐릭터만 아래 후보에서 고르세요.
- 후보 설명에 근거가 있을 때만 고르고, 애매하면 제외하세요.
- 조건과 잘 맞는 순서대로 최대 {max_results}명, 캐릭터 이름만 담은 JSON 배열로만 출력하세요. 맞는 후보가 없으면 [].

[사용자 조건] {condition}
[후보]
{lines}
"""
    try:
        raw = ask_llm(prompt)
    except MissingKeyError:
        raise
    except Exception:
        log.exception("조건 탐색 선별 실패")
        return []

    valid = {c["name"] for c in candidates}
    names: list[str] = []
    for n in parse_json_list(raw):
        if isinstance(n, str) and n in valid and n not in names:
            names.append(n)
    return names[:max_results]


def find_characters(condition: str, k: int = 10, max_results: int = 6) -> list[dict]:
    """자연어 조건 → 의미 검색 → LLM 선별. 조건과 맞지 않는 캐릭터는 섞이지 않고, 없으면 빈 리스트."""
    names = _select_by_condition(condition, _semantic_candidates(condition, k), max_results)
    chars = [get_character(n) for n in names]
    return [c for c in chars if c]


# -------------------------------------------------------------------
# 특화 기능 1: 소울메이트 (F2010) — 조건 적합도 + 생일 월 일치 점수
# -------------------------------------------------------------------
def match_soulmates(condition: str, birth_month: int, k: int = 10) -> list[dict]:
    """조건(동물·성향)과 탄생월로 소울메이트 후보를 점수순으로 돌려준다.

    점수 = 조건 적합 점수 + 생일 월 일치 보너스
    - 후보 풀: 조건과 의미가 가까운 캐릭터 + 같은 달에 태어난 캐릭터
    - 조건 적합 점수: LLM 선별 순위 (1위 N점 ~ N위 1점). LLM이 고르지 않은 캐릭터는 월이 같아도 제외
    - 생일 월 보너스: config.BIRTH_MONTH_BONUS 점
    """
    max_results = config.SOULMATE_MAX_RESULTS

    candidates = _semantic_candidates(condition, k)
    seen = {c["name"] for c in candidates}
    for c in characters_with_birth_month(birth_month):  # 생일 월이 같은 캐릭터도 후보 풀에 넣는다
        name = char_name(c)
        if name not in seen:
            seen.add(name)
            candidates.append({"name": name, "text": make_character_text(c)})

    names = _select_by_condition(condition, candidates, max_results)

    results = []
    for rank, name in enumerate(names):
        char = get_character(name)
        if not char:
            continue
        cond_score = max_results - rank
        score = cond_score
        reasons = [f"조건 적합 {cond_score}점 (선별 {rank + 1}순위)"]
        month_match = get_birth_month(char) == birth_month
        if month_match:
            score += config.BIRTH_MONTH_BONUS
            reasons.append(f"🎂 생일 {birth_month}월 일치 +{config.BIRTH_MONTH_BONUS}점")
        results.append(
            {"char": char, "score": score, "reasons": reasons, "month_match": month_match}
        )
    results.sort(key=lambda r: r["score"], reverse=True)  # 동점이면 조건 순위 유지(안정 정렬)
    return results


def generate_soulmate_report(
    user_info: dict, target_char: dict, sources: list[dict], match_reasons: list[str] | None = None
) -> str:
    """색인된 근거 문서만으로 소울메이트 큐레이션 리포트를 쓴다."""
    rag_context = "\n\n".join(f"- {s['text']}" for s in sources)
    reasons = "\n    ".join(f"- {r}" for r in (match_reasons or [])) or "- (없음)"
    prompt = f"""
    당신은 산리오 캐릭터 연구소의 '소울메이트 큐레이터'입니다.
    사용자의 정보와 캐릭터의 공식 프로필/위키 근거를 바탕으로 왜 이 캐릭터가 사용자의 소울메이트인지 위트 있고 감성적으로 분석해 주세요.

    [사용자 프로필]
    - 탄생월: {user_info['birth_month']}월
    - 닮은 동물/모티브: {user_info['favorite_animal']}
    - 성향/고민 키워드: {user_info['preference_keyword']}

    [선정된 소울메이트 캐릭터 정보]
    - 캐릭터명: {target_char.get('공식명(한국어)')}
    - 기본 성격: {target_char.get('성격(한국어)')}
    - 프로필: {target_char.get('프로필(한국어)')}

    [매칭 점수 근거]
    {reasons}

    [RAG 위키/검색 근거]
    {rag_context}

    [답변 작성 규칙]
    1. 반드시 제공된 프로필과 RAG 근거만을 바탕으로 사실에 근거하여 작성하세요.
    2. 아래 3가지 목차로 나누어 작성해 주세요:
       - 💘 **운명의 케미스트리 포인트** (사용자의 조건과 캐릭터의 공통점/매력 분석. 생일 월이 일치했다면 그 점도 언급)
       - ☕ **함께하면 좋은 추천 일상 힐링 스팟/활동**
       - 💌 **{target_char.get('공식명(한국어)')}가 전하는 한 줄 응원 메시지** (캐릭터 성격에 맞춘 말투)
    3. 근거에 없는 사실을 섣불리 지어내지 마세요.
    """
    return ask_llm(prompt)


# -------------------------------------------------------------------
# 특화 기능 2: 사실 판정기 (F2010) — 색인된 문서만 근거로 주장 판정
# -------------------------------------------------------------------
VERDICTS = ("사실", "거짓", "일부 사실", "확인 불가")
_VERDICT_RE = re.compile(r"판정\s*[:：]\s*\**\s*(일부\s*사실|사실|거짓|확인\s*불가)")
_CITE_RE = re.compile(r"\[근거\s*[\d,\s]+\]")


def _judge_prompt(item: str, claim: str, sources: list[dict]) -> str:
    context = "\n\n".join(
        f"[근거 {i}] ({s['type']}) {s['title']}\n{s['text']}"
        for i, s in enumerate(sources, start=1)
    )
    return f"""
당신은 산리오 캐릭터 도감의 '사실 판정관'입니다. 아래 [문서]만 근거로 사용자의 주장이 사실인지 판정하세요.

[판정 규칙]
- 문서 내용과 일치하면 '사실', 문서 내용과 어긋나면 '거짓'.
- 주장의 일부만 문서로 확인되고 나머지는 틀리거나 확인되지 않으면 '일부 사실'.
- 문서만으로 알 수 없으면 '확인 불가'. 아는 지식으로 보충해서 판정하지 마세요.
- '사실', '거짓', '일부 사실' 판정에는 근거가 된 문서 번호를 [근거 N] 형태로 반드시 인용하세요.

[출력 형식]
첫 줄: 판정: 사실 / 거짓 / 일부 사실 / 확인 불가 중 하나
다음 줄부터: 3문장 이내의 판정 이유 (인용은 [근거 N])

[문서]
{context}

[캐릭터]
{item}

[판정할 주장]
{claim}
"""


def _parse_verdict(raw: str) -> tuple[str, str]:
    m = _VERDICT_RE.search(raw or "")
    if not m:
        return "확인 불가", (raw or "").strip()
    label = re.sub(r"\s+", "", m.group(1))
    verdict = {"일부사실": "일부 사실", "확인불가": "확인 불가"}.get(label, label)
    return verdict, raw[m.end():].strip(" \n:：-")


def judge_claim(item: str, claim: str) -> dict:
    """캐릭터에 대한 주장을 근거 문서로 판정한다.

    반환: {"verdict", "explanation", "sources", "notice", "note"}
    근거 번호를 인용하지 못한 판정은 ‘확인 불가’로 낮춘다. (추측 판정 방지)
    """
    found = retrieve_sources(item, claim)
    sources = found["sources"]
    raw = ask_llm(_judge_prompt(item, claim, sources))
    verdict, explanation = _parse_verdict(raw)

    note = ""
    if verdict in ("사실", "거짓", "일부 사실") and not _CITE_RE.search(explanation):
        verdict = "확인 불가"
        note = "근거 번호를 인용하지 못해 ‘확인 불가’로 처리했어요."
    return {
        "verdict": verdict,
        "explanation": explanation,
        "sources": sources,
        "notice": found["notice"],
        "note": note,
    }
