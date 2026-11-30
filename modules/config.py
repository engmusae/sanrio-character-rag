"""프로젝트 전역 설정.

- 청크 크기 / 중복 길이 / Top-k / MMR 여부는 코드가 아니라 여기(또는 .env)에서 바꾼다. (F2005, F2006, F2014)
- API 키는 환경변수로만 읽는다. (NF2003)
"""
import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


# --- API ---------------------------------------------------------
GMS_KEY = os.getenv("GMS_KEY") or os.getenv("OPENAI_API_KEY")
GMS_BASE_URL = os.getenv(
    "GMS_BASE_URL", "https://gms.ssafy.io/gmsapi/api.openai.com/v1/"
)
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

# --- 데이터 / Vector DB -------------------------------------------
DATA_PATHS = ["data/sanrio_characters.json", "../data/sanrio_characters.json"]
VECTOR_DB_DIR = "./vector_db"
META_COLLECTION = "sanrio_meta"  # 캐릭터 메타데이터 (RAG 1)
WIKI_COLLECTION = "sanrio_wiki"  # 위키백과 청크 (RAG 2)
COLLECTED_CACHE_FILE = os.path.join(VECTOR_DB_DIR, "collected_queries.json")

# --- 청킹 / 검색 (바꿔가며 비교해 보세요) ---------------------------
CHUNK_SIZE = _int("CHUNK_SIZE", 1000)
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 200)
WIKI_TOP_K = _int("WIKI_TOP_K", 4)  # 메타데이터 1건은 항상 포함 + 위키 청크 Top-k
USE_MMR = os.getenv("USE_MMR", "false").lower() == "true"  # F2014
MMR_FETCH_K = _int("MMR_FETCH_K", 20)  # MMR 후보 수

# --- 소울메이트 매칭 -----------------------------------------------
BDAY_PATHS = ["data/bday.json", "../data/bday.json"]  # 캐릭터 생일 데이터
BIRTH_MONTH_BONUS = _int("BIRTH_MONTH_BONUS", 3)  # 생일 월이 같으면 더하는 점수
SOULMATE_MAX_RESULTS = _int("SOULMATE_MAX_RESULTS", 6)  # 조건 적합 순위 점수: 1위 N점 ~ N위 1점

# --- 수집 ---------------------------------------------------------
WIKI_API_URL = "https://ko.wikipedia.org/w/api.php"
# 위키백과 정책상 연락 가능한 식별 정보를 UA에 넣어야 한다. (NF2006)  .env 의 WIKI_CONTACT 에 이메일/URL 입력
WIKI_CONTACT = os.getenv("WIKI_CONTACT", "contact-not-set")
WIKI_USER_AGENT = f"SanrioRAGBot/1.0 ({WIKI_CONTACT})"
WIKI_CANDIDATES_PER_QUERY = 5  # 검색어 1개당 후보 문서 수
MAX_KEYWORDS = 3  # 프롬프트1이 뽑는 검색어 최대 개수
MAX_OWN_DOCS = 2  # 캐릭터 본인 문서 최대 개수(선별 없이 항상 색인)
MAX_SELECTED_DOCS = 3  # 프롬프트2가 고르는 문서 최대 개수
API_CALL_INTERVAL = 0.5  # 외부 호출 간격(초)
API_MAX_RETRIES = 3

# 별칭 중 너무 일반적이라 검색어로 쓰면 엉뚱한 문서가 걸리는 단어
GENERIC_BLACKLIST = {
    "개", "고양이", "토끼", "쥐", "사람", "요정", "왕", "말", "동물",
    "당나귀", "별", "쌍둥이", "곰", "판다", "리본", "곰·판다",
}
