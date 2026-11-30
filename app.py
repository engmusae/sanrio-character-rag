"""UI 영역 (Streamlit). 수집·색인·검색·생성 로직은 modules/ 에 있고, 여기는 화면만 담당한다. (NF2005)"""
import datetime
import html
import logging
import math
import random
import re
from pathlib import Path

import streamlit as st

# set_page_config 는 반드시 첫 번째 Streamlit 명령이어야 한다
st.set_page_config(
    page_title="산리오 캐릭터 도감 | Sanrio Character Lab",
    page_icon="🎀",
    layout="wide",
)

from modules import config  # noqa: E402
from modules.clients import MissingKeyError  # noqa: E402
from modules.data_loader import clean, clean_year, has_birthday_data, load_characters  # noqa: E402
from modules.features import (  # noqa: E402
    find_characters,
    generate_soulmate_report,
    judge_claim,
    match_soulmates,
)
from modules.rag_pipeline import retrieve_sources, stream_rag  # noqa: E402
from modules.vector_store import count_collection  # noqa: E402

log = logging.getLogger(__name__)

# 답변 본문의 [근거 3], [근거 3, 5] 표기를 찾기 위한 정규식 (F2008)
CITE_PATTERN = re.compile(r"\[근거\s*([\d,\s]+)\]")

try:
    characters_data = load_characters()
except Exception:
    log.exception("캐릭터 데이터 로드 실패")
    st.error("캐릭터 데이터(data/sanrio_characters.json)를 불러오지 못했어요.")
    characters_data = []


# -------------------------------------------------------------------
# 근거 표시 (F2008)
# -------------------------------------------------------------------
def cited_sources(answer: str, sources: list[dict]) -> list[tuple[int, dict]]:
    """답변이 실제로 인용한 근거만 (번호, 문서)로 돌려준다."""
    numbers = {
        int(n)
        for group in CITE_PATTERN.findall(answer)
        for n in group.split(",")
        if n.strip().isdigit()
    }
    return [(i, s) for i, s in enumerate(sources, start=1) if i in numbers]


def render_sources(answer: str, sources: list[dict]) -> None:
    """답변 아래 근거 목록 표시. 인용이 없으면 안내 (F2008, F2012)"""
    used = cited_sources(answer, sources)
    if not used:
        st.caption("ⓘ 답변에 인용된 명시적 근거 번호가 없습니다. (기본 프로필 참고)")
        with st.expander(f"전체 참고 문서 ({len(sources)}건)"):
            for i, source in enumerate(sources, start=1):
                st.markdown(
                    f"**[근거 {i}] ({source['type']})** {source['title']} ·"
                    f" [원문]({source['url']})"
                )
                st.caption(source["text"][:160].replace("\n", " ") + "…")
        return

    with st.expander(f"답변에 사용한 근거 {len(used)}건"):
        for number, source in used:
            st.markdown(
                f"**[근거 {number}] ({source['type']})** {source['title']} ·"
                f" [원문]({source['url']})"
            )
            st.caption(source["text"][:160].replace("\n", " ") + "…")


# -------------------------------------------------------------------
# UI 헬퍼
# -------------------------------------------------------------------
def esc(v) -> str:
    """HTML 주입/LaTeX($) 오인 방지용 이스케이프"""
    return html.escape(clean(v)).replace("$", "&#36;").replace("\n", "<br>")


def img_tag(url, alt: str) -> str:
    url = clean(url)
    if not url:
        return '<span class="noimg">🎀</span>'
    return (
        f'<img src="{html.escape(url)}" alt="{html.escape(alt)}" '
        'loading="lazy" referrerpolicy="no-referrer">'
    )


def card_container(key: str):
    """key 지원(Streamlit 1.39+)이면 CSS 타깃용 key 컨테이너, 아니면 기본 테두리 컨테이너"""
    try:
        return st.container(key=key)
    except TypeError:
        return st.container(border=True)


def char_hero_html(char: dict, badge: str = "", short: bool = False) -> str:
    """이미지 왼쪽 / 이름·정보 오른쪽 가로 카드"""
    raw_name = clean(char.get("공식명(한국어)"))
    debut = clean_year(char.get("데뷔 연도"))
    profile = clean(char.get("프로필(한국어)"))
    trait = clean(char.get("성격(한국어)"))
    link = clean(char.get("공식 상세 페이지"))

    if short and len(profile) > 90:
        profile = profile[:90].rstrip() + "…"

    chips = ""
    if badge:
        chips += f'<span class="chip pink">{esc(badge)}</span>'
    if debut:
        chips += f'<span class="chip">🎂 {esc(debut)}년 데뷔</span>'

    parts = [
        '<div class="dcard">',
        f'<div class="dcard-img">{img_tag(char.get("이미지 URL"), raw_name)}</div>',
        '<div class="dcard-info">',
        f'<div class="dname">{esc(raw_name)}</div>',
        f"<div>{chips}</div>",
    ]
    if profile:
        parts.append(f'<div class="ddesc">{esc(profile)}</div>')
    if trait and not short:
        parts.append(f'<div class="trait">💖 <b>성격 & 특징</b><br>{esc(trait)}</div>')
    if link.startswith("http") and not short:
        parts.append(
            f'<a class="pill-link" href="{html.escape(link)}" '
            'target="_blank" rel="noopener">공식 페이지 ↗</a>'
        )
    parts.append("</div></div>")
    return "".join(parts)


def gallery_card_html(char: dict, idx: int) -> str:
    raw_name = clean(char.get("공식명(한국어)"))
    debut = clean_year(char.get("데뷔 연도"))
    sub = f"🎂 {esc(debut)}년 데뷔" if debut else "🎀 산리오 친구"
    return (
        f'<div class="cc-thumb p{idx % 4}">{img_tag(char.get("이미지 URL"), raw_name)}</div>'
        f'<div class="cc-name">{esc(raw_name)}</div>'
        f'<div class="cc-sub">{sub}</div>'
    )


# ---- 상태 & 콜백 -------------------------------------------------
ALL_CHARS = [c for c in characters_data if clean(c.get("공식명(한국어)"))]
CHAR_BY_NAME = {clean(c.get("공식명(한국어)")): c for c in ALL_CHARS}

COLS = 4
PER_PAGE = 8

QUICK_QUESTIONS = [
    ("🎂 데뷔는 언제야?", "{name}의 데뷔 시기를 알려줘"),
    ("💖 성격이 어때?", "{name}의 성격은 어때?"),
    ("🧸 친구들은 누구야?", "{name}의 친구들은 누구야?"),
    ("🍰 좋아하는 것들", "{name}의 좋아하는 것과 취미를 알려줘"),
]

st.session_state.setdefault("selected_char", None)
st.session_state.setdefault("gallery_page", 0)
if st.session_state.selected_char not in CHAR_BY_NAME:
    st.session_state.selected_char = None


def pick_character(name: str):
    st.session_state.selected_char = name


def back_to_gallery():
    st.session_state.selected_char = None


def pick_random():
    if CHAR_BY_NAME:
        st.session_state.selected_char = random.choice(list(CHAR_BY_NAME))


def set_page(p: int):
    st.session_state.gallery_page = p


def reset_page():
    st.session_state.gallery_page = 0


def ask_quick(question: str):
    st.session_state.pending_question = question


def clear_nl():
    st.session_state.pop("nl_results", None)
    st.session_state.pop("nl_query", None)


# -------------------------------------------------------------------
# 스타일 (static/style.css) + 히어로 + 사이드바 + 시스템 안내
# -------------------------------------------------------------------
_css = (Path(__file__).parent / "static" / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{_css}</style>", unsafe_allow_html=True)

meta_count = count_collection(config.META_COLLECTION)
wiki_count = count_collection(config.WIKI_COLLECTION)

with st.sidebar:
    st.markdown("### 📊 색인 현황")
    st.metric("캐릭터 메타데이터 색인", f"{meta_count}건")
    st.metric("수집된 위키 청크", f"{wiki_count}건")
    st.caption(
        f"청크 {config.CHUNK_SIZE}자 / 중복 {config.CHUNK_OVERLAP}자 · "
        f"위키 Top-k {config.WIKI_TOP_K} · {'MMR' if config.USE_MMR else '유사도'} 검색"
    )

st.markdown(
    f"""<div class="hero">
<div class="hero-deco">🎀✨🧸</div>
<span class="hero-badge">🎀 Sanrio Character Lab</span>
<div class="hero-title">산리오 캐릭터 도감</div>
<div class="hero-sub">총 {len(ALL_CHARS)}명의 친구들이 기다리는 중! 궁금한 건 뭐든 물어봐 — 근거까지 콕 짚어줄게 ✨</div>
</div>""",
    unsafe_allow_html=True,
)

# F2012: 키 누락 / 색인 없음 안내
if not config.GMS_KEY:
    st.error("🔑 GMS_KEY가 설정되지 않았어요. 프로젝트 폴더의 `.env` 파일을 확인해 주세요.")
if meta_count == 0:
    st.warning(
        "📭 캐릭터 색인이 비어 있어요. 터미널에서 `python -m modules.vector_store` 를 실행한 뒤 새로고침해 주세요."
    )

tab1, tab2, tab3 = st.tabs(
    ["📖 캐릭터 도감 & Q&A", "💘 나만의 소울메이트 찾기", "🕵️ 사실 판정기"]
)


# =============================================================
# TAB 1: 도감 갤러리 → 캐릭터 상세 + RAG Q&A
# =============================================================
def run_chat_turn(item: str, question: str, session_key: str, avatar: str):
    """질문 1회 처리. 수집·검색·생성은 modules.rag_pipeline(LangGraph) 이 맡는다."""
    st.session_state[session_key].append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🙋"):
        st.markdown(question)

    answer, sources, failed = "", [], False
    with st.chat_message("assistant", avatar=avatar):
        try:
            with st.status("🔍 위키 문서를 수집하고 근거를 찾는 중...", expanded=False) as status:
                for node, update in stream_rag(item, question):
                    if node == "retrieve":
                        sources = update.get("sources", [])
                        status.update(label=f"문서 {len(sources)}건 확보 · 답변 쓰는 중...")
                        st.caption(" · ".join(s["title"] for s in sources))
                        if update.get("notice"):
                            st.caption(f"ⓘ {update['notice']}")
                    elif node == "generate":
                        answer = update.get("answer", "")
                status.update(label=f"문서 {len(sources)}건으로 답변 완료", state="complete")
        except MissingKeyError:
            failed = True
            st.error("🔑 GMS_KEY가 설정되지 않았어요. `.env` 파일을 확인해 주세요.")
        except Exception:
            failed = True
            log.exception("RAG 파이프라인 오류")
            st.error("앗, 답변을 만드는 중에 문제가 생겼어요. 잠시 후 다시 시도해 주세요.")

        if answer:
            st.markdown(answer)
            render_sources(answer, sources)
        elif not failed:
            st.error("답변을 만들지 못했어요. 잠시 후 다시 시도해 주세요.")

    if answer:
        st.session_state[session_key].append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


def render_cards(chars: list[dict], prefix: str, base_idx: int = 0):
    for row_start in range(0, len(chars), COLS):
        cols = st.columns(COLS)
        for offset, (col, char) in enumerate(zip(cols, chars[row_start:row_start + COLS])):
            gi = base_idx + row_start + offset
            name = clean(char.get("공식명(한국어)"))
            with col:
                with card_container(f"card_{prefix}_{gi}"):
                    st.markdown(gallery_card_html(char, gi), unsafe_allow_html=True)
                    st.button(
                        "만나보기 💕",
                        key=f"pick_{prefix}_{gi}",
                        on_click=pick_character,
                        args=(name,),
                        use_container_width=True,
                    )


def render_nl_search():
    """F2011: 자연어 조건 → 메타데이터 색인 검색 → LLM 선별 → 카드 → 클릭하면 그 캐릭터 대화로 이동"""
    with st.expander("🔮 이런 친구 찾아줘 · AI 조건 검색"):
        cond = st.text_input(
            "조건",
            key="nl_condition",
            placeholder="예: 느긋하고 먹는 걸 좋아하는 친구",
            label_visibility="collapsed",
        )
        if st.button("🔍 찾아보기", key="nl_search_btn", type="primary"):
            if not cond.strip():
                st.warning("조건을 한 줄만 적어주세요 🥺")
            else:
                with st.spinner("💫 조건에 맞는 친구들을 찾는 중..."):
                    try:
                        found = find_characters(cond.strip())
                        st.session_state.nl_results = [
                            clean(c.get("공식명(한국어)")) for c in found
                        ]
                        st.session_state.nl_query = cond.strip()
                    except MissingKeyError:
                        st.error("🔑 GMS_KEY가 설정되지 않았어요. `.env` 파일을 확인해 주세요.")
                    except Exception:
                        log.exception("조건 탐색 오류")
                        st.error("검색 중 문제가 생겼어요. 색인이 만들어졌는지 확인해 주세요.")

    results = st.session_state.get("nl_results")
    if results is not None:
        st.markdown(
            f'<div class="section-title">🔮 “{esc(st.session_state.get("nl_query", ""))}”에 맞는 친구들</div>',
            unsafe_allow_html=True,
        )
        chars = [CHAR_BY_NAME[n] for n in results if n in CHAR_BY_NAME]
        if chars:
            render_cards(chars, "nl")
        else:
            st.info("조건에 딱 맞는 친구를 못 찾았어요 🥲 조건을 조금 바꿔볼까요?")
        st.button("✖ 결과 닫기", key="nl_clear", on_click=clear_nl)


def render_gallery():
    # 검색 + 랜덤 뽑기
    c_search, c_rand = st.columns([4, 1])
    with c_search:
        query = st.text_input(
            "캐릭터 검색",
            key="gallery_search",
            placeholder="🔍 캐릭터 이름으로 찾아보기",
            label_visibility="collapsed",
            on_change=reset_page,
        )
    with c_rand:
        st.button("🎲 랜덤 뽑기", on_click=pick_random, use_container_width=True, key="rand_btn")

    render_nl_search()

    q = query.strip().lower()
    if q:
        filtered = [
            c for c in ALL_CHARS
            if q in (
                clean(c.get("공식명(한국어)")) + " " + clean(c.get("검색용 이름/별칭"))
            ).lower()
        ]
    else:
        filtered = ALL_CHARS

    # 오늘의 픽 (날짜 기반 고정 → 매일 바뀜)
    if not q and ALL_CHARS:
        pick = ALL_CHARS[datetime.date.today().toordinal() % len(ALL_CHARS)]
        pick_name = clean(pick.get("공식명(한국어)"))
        st.markdown(
            char_hero_html(pick, badge="✨ 오늘의 픽", short=True),
            unsafe_allow_html=True,
        )
        st.button(
            f"💕 {pick_name} 만나러 가기",
            key="today_pick_btn",
            type="primary",
            on_click=pick_character,
            args=(pick_name,),
        )

    st.markdown('<div class="section-title">🧸 전체 친구들</div>', unsafe_allow_html=True)

    if not filtered:
        st.info("앗, 그런 친구는 아직 도감에 없어요 🥲 다른 이름으로 찾아볼까요?")
        return

    total = len(filtered)
    pages = max(1, math.ceil(total / PER_PAGE))
    page = min(st.session_state.gallery_page, pages - 1)
    start = page * PER_PAGE
    chunk = filtered[start:start + PER_PAGE]
    st.caption(f"{total}명 중 {start + 1}–{start + len(chunk)}번째 친구들")

    render_cards(chunk, "g", base_idx=start)

    st.write("")
    c_prev, c_mid, c_next = st.columns([1, 2, 1])
    with c_prev:
        st.button(
            "◀ 이전", key="prev_page", disabled=page == 0,
            on_click=set_page, args=(page - 1,), use_container_width=True,
        )
    with c_mid:
        st.markdown(
            f'<div class="page-indicator">{page + 1} / {pages}</div>',
            unsafe_allow_html=True,
        )
    with c_next:
        st.button(
            "다음 ▶", key="next_page", disabled=page >= pages - 1,
            on_click=set_page, args=(page + 1,), use_container_width=True,
        )


def render_detail(item: str):
    char = CHAR_BY_NAME[item]
    img_url = clean(char.get("이미지 URL"))
    avatar = img_url if img_url else "🎀"

    st.button("← 도감으로", key="back_btn", on_click=back_to_gallery)
    st.markdown(char_hero_html(char), unsafe_allow_html=True)

    session_key = f"messages_{item}"
    if session_key not in st.session_state:
        st.session_state[session_key] = []

    st.markdown('<div class="section-title">💬 이런 거 물어볼까?</div>', unsafe_allow_html=True)
    chip_cols = st.columns(len(QUICK_QUESTIONS))
    for i, (col, (label, template)) in enumerate(zip(chip_cols, QUICK_QUESTIONS)):
        with col:
            st.button(
                label,
                key=f"quick_{i}",
                on_click=ask_quick,
                args=(template.format(name=item),),
                use_container_width=True,
            )

    for message in st.session_state[session_key]:
        role_avatar = avatar if message["role"] == "assistant" else "🙋"
        with st.chat_message(message["role"], avatar=role_avatar):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message["content"], message.get("sources", []))

    typed = st.chat_input(f"'{item}'에 대해 궁금한 점을 물어보세요")
    question = typed or st.session_state.pop("pending_question", None)
    if question:
        run_chat_turn(item, question, session_key, avatar)


with tab1:
    if st.session_state.selected_char:
        render_detail(st.session_state.selected_char)
    else:
        render_gallery()


# =============================================================
# TAB 2: 소울메이트 큐레이션 (F2010) — 후보 탐색은 F2011 의 의미 검색을 재사용
# =============================================================
def render_soulmate_result(res: dict):
    if res.get("empty"):
        st.info("조건에 딱 맞는 친구를 못 찾았어요 🥲 동물이나 키워드를 바꿔서 다시 해볼까요?")
        return

    char = res["char"]
    char_name = clean(char.get("공식명(한국어)"))

    st.markdown(
        f'<div class="match-banner">✨ 매칭 완료! 당신의 소울메이트는 '
        f'<span style="font-size:1.4rem">{esc(char_name)}</span> 💕</div>',
        unsafe_allow_html=True,
    )
    reasons = res.get("reasons") or []
    if reasons:
        st.caption("💡 매칭 점수 — " + " · ".join(reasons))
    if not res.get("birthday_data"):
        st.caption("ⓘ 생일 데이터를 찾지 못해 탄생월은 점수에 반영되지 않았어요.")
    st.markdown(char_hero_html(char, badge="💘 나의 소울메이트"), unsafe_allow_html=True)

    exclude_keys = [
        "공식 캐릭터 ID", "WordPress ID", "데이터 출처 파일",
        "최근 수정일", "검색용 이름/별칭", "공식명(한국어)", "이미지 URL",
        "프로필(한국어)", "성격(한국어)", "데뷔 연도", "공식 상세 페이지",
    ]
    other_items = {}
    for k, v in char.items():
        if k in exclude_keys:
            continue
        val = clean(v)
        if val:
            other_items[k] = val

    if other_items:
        with st.expander("📋 상세 프로필 더보기"):
            keys = list(other_items.keys())
            for i in range(0, len(keys), 2):
                c1, c2 = st.columns(2)
                for col, k in zip((c1, c2), keys[i:i + 2]):
                    v = other_items[k]
                    with col:
                        if v.startswith("http"):
                            st.markdown(f"🔗 **{k}**\n\n[바로가기]({v})")
                        else:
                            st.markdown(f"📌 **{k}**\n\n{v}")

    with card_container("report_card"):
        st.markdown("### 💌 소울메이트 매칭 큐레이션 리포트")
        st.markdown(res["report"])

    rag_sources = res["sources"]
    with st.expander(f"📚 [{char_name}] 분석에 활용된 근거 문서 ({len(rag_sources)}건)"):
        for idx, src in enumerate(rag_sources, 1):
            st.write(f"**[{idx}] {src['title']}** ({src['type']})")
            st.caption(src["text"][:200] + "...")
            if src.get("url"):
                st.markdown(f"[원문링크]({src['url']})")


with tab2:
    st.markdown('<div class="section-title">🔮 나의 성향으로 찾는 산리오 소울메이트</div>', unsafe_allow_html=True)
    st.caption("좋아하는 동물·성향으로 어울리는 친구를 고르고, 같은 달에 태어난 친구에겐 보너스 점수를 줘요 🎂")

    col1, col2 = st.columns(2)
    with col1:
        birth_month = st.number_input("🎂 탄생월 (1~12월)", min_value=1, max_value=12, value=1, key="soul_month")
        favorite_animal = st.text_input(
            "🐰 좋아하는 동물/모티브", "", key="soul_animal",
            placeholder="예: 강아지, 토끼, 곰, 펭귄, 달걀",
        )
    with col2:
        preference_keyword = st.text_input(
            "💭 나의 고민이나 성향 키워드", "", key="soul_keyword",
            placeholder="예: 느긋함, 다정함, 디저트, 여행",
        )

    if st.button("💘 내 소울메이트 매칭받기", type="primary", key="soul_btn"):
        if not favorite_animal.strip() and not preference_keyword.strip():
            st.warning("동물이나 성향 키워드 중 하나는 알려줘야 찾아줄 수 있어요 🥺")
        else:
            with st.spinner("💫 당신의 조건과 산리오 위키 데이터를 분석하는 중..."):
                try:
                    cond_parts = []
                    if favorite_animal.strip():
                        cond_parts.append(f"좋아하는 동물/모티브: {favorite_animal.strip()}")
                    if preference_keyword.strip():
                        cond_parts.append(f"성향/키워드: {preference_keyword.strip()}")

                    # 조건 적합도 + 생일 월 일치 점수로 순위를 매긴다
                    matches = match_soulmates(", ".join(cond_parts), birth_month)
                    if not matches:
                        st.session_state["soul_result"] = {"empty": True}
                    else:
                        top = matches[0]
                        best = top["char"]
                        best_name = clean(best.get("공식명(한국어)"))
                        found = retrieve_sources(best_name, f"{best_name}의 성격과 특징")
                        user_info = {
                            "birth_month": birth_month,
                            "favorite_animal": favorite_animal,
                            "preference_keyword": preference_keyword,
                        }
                        report = generate_soulmate_report(
                            user_info, best, found["sources"], top["reasons"]
                        )
                        # 탭 전환·다른 버튼 클릭으로 rerun 되어도 결과가 안 사라지도록 저장
                        st.session_state["soul_result"] = {
                            "char": best,
                            "report": report,
                            "sources": found["sources"],
                            "reasons": top["reasons"],
                            "birthday_data": has_birthday_data(),
                        }
                except MissingKeyError:
                    st.session_state.pop("soul_result", None)
                    st.error("🔑 GMS_KEY가 설정되지 않았어요. `.env` 파일을 확인해 주세요.")
                except Exception:
                    st.session_state.pop("soul_result", None)
                    log.exception("소울메이트 매칭 오류")
                    st.error("매칭 중 문제가 생겼어요. 색인이 만들어졌는지 확인하고 다시 시도해 주세요.")

    if st.session_state.get("soul_result"):
        render_soulmate_result(st.session_state["soul_result"])


# =============================================================
# TAB 3: 사실 판정기 (F2010) — 색인된 문서만 근거로 주장 판정
# =============================================================
VERDICT_STYLE = {
    "사실": ("✅", "v-true"),
    "거짓": ("❌", "v-false"),
    "일부 사실": ("🌗", "v-part"),
    "확인 불가": ("🤷", "v-unk"),
}
FC_PLACEHOLDER = "(캐릭터를 골라주세요)"


def render_fact_result(res: dict):
    icon, cls = VERDICT_STYLE.get(res["verdict"], ("🤷", "v-unk"))
    st.markdown(
        f'''<div class="verdict {cls}"><span class="verdict-icon">{icon}</span>
<div><div class="verdict-label">판정: {esc(res["verdict"])}</div>
<div class="verdict-claim">“{esc(res["claim"])}” — {esc(res["item"])}</div></div></div>''',
        unsafe_allow_html=True,
    )
    with card_container("report_fact"):
        st.markdown(res["explanation"] or "판정 이유를 만들지 못했어요.")
    if res.get("note"):
        st.caption(f"ⓘ {res['note']}")
    if res.get("notice"):
        st.caption(f"ⓘ {res['notice']}")
    render_sources(res["explanation"], res["sources"])


with tab3:
    st.markdown('<div class="section-title">🕵️ 산리오 사실 판정기</div>', unsafe_allow_html=True)
    st.caption("소문이나 설정이 진짜일까? 도감 문서만 근거로 판정해요. 문서로 확인되지 않으면 ‘확인 불가’예요.")

    fc1, fc2 = st.columns([1, 2])
    with fc1:
        fc_name = st.selectbox("캐릭터", [FC_PLACEHOLDER] + list(CHAR_BY_NAME), key="fc_char")
    with fc2:
        fc_claim = st.text_input("판정할 주장", key="fc_claim", placeholder="예: 시나모롤은 토끼다")

    if st.button("🔎 판정하기", type="primary", key="fc_btn"):
        if fc_name == FC_PLACEHOLDER or not fc_claim.strip():
            st.warning("캐릭터와 판정할 주장을 모두 입력해 주세요 🥺")
        else:
            try:
                with st.status("🔍 근거 문서를 모으고 판정하는 중...", expanded=False) as status:
                    result = judge_claim(fc_name, fc_claim.strip())
                    status.update(
                        label=f"문서 {len(result['sources'])}건으로 판정 완료", state="complete"
                    )
                st.session_state["fc_result"] = {**result, "item": fc_name, "claim": fc_claim.strip()}
            except MissingKeyError:
                st.session_state.pop("fc_result", None)
                st.error("🔑 GMS_KEY가 설정되지 않았어요. `.env` 파일을 확인해 주세요.")
            except Exception:
                st.session_state.pop("fc_result", None)
                log.exception("사실 판정 오류")
                st.error("판정 중 문제가 생겼어요. 잠시 후 다시 시도해 주세요.")

    if st.session_state.get("fc_result"):
        render_fact_result(st.session_state["fc_result"])
