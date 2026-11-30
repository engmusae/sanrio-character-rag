"""데이터 준비 영역: 캐릭터 메타데이터 로드 + 색인 텍스트 구성 (F2001) + 생일 월 조회.

도메인(산리오)에 묶인 코드는 이 파일에 모은다. (NF2005)
import 할 때 파일을 읽거나 출력하지 않는다.
"""
import json
import os
import re
from functools import lru_cache

from modules import config

DEFAULT_OFFICIAL_URL = "https://www.sanrio.co.jp/"


def clean(v) -> str:
    """None / nan 을 빈 문자열로 정리"""
    if v is None:
        return ""
    s = str(v).strip()
    return "" if s.lower() in ("nan", "none") else s


def clean_year(v) -> str:
    s = clean(v)
    return s[:-2] if s.endswith(".0") else s


def load_characters() -> list[dict]:
    for path in config.DATA_PATHS:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError("data/sanrio_characters.json 을 찾을 수 없습니다.")


def char_name(char: dict) -> str:
    return clean(char.get("공식명(한국어)"))


def char_id(char: dict) -> str:
    """Vector DB 청크 ID로 쓰는 항목 ID. 공식 ID가 없으면 이름."""
    cid = clean_year(char.get("공식 캐릭터 ID"))
    return cid or char_name(char)


def official_url(char: dict) -> str:
    return clean(char.get("공식 상세 페이지")) or DEFAULT_OFFICIAL_URL


def get_aliases(char: dict) -> list[str]:
    """검색용 별칭. 너무 일반적인 단어(블랙리스트)와 1글자는 제외."""
    raw = clean(char.get("검색용 이름/별칭"))
    name = char_name(char)
    aliases = []
    for a in raw.split(","):
        a = a.strip()
        if len(a) >= 2 and a != name and a not in config.GENERIC_BLACKLIST and a not in aliases:
            aliases.append(a)
    return aliases


@lru_cache(maxsize=1)
def _name_index() -> dict:
    return {char_name(c): c for c in load_characters() if char_name(c)}


def get_character(name: str):
    return _name_index().get(name)


def make_character_text(char: dict) -> str:
    """캐릭터 1건을 검색용 텍스트 1개로 합친다. (F2001)

    사용자가 무엇으로 캐릭터를 찾을지(이름·데뷔·성격·취미·소개)를 모두 넣는다.
    값이 없는 필드는 건너뛴다.
    """
    parts = [f"산리오 캐릭터 이름: {char_name(char) or '이름 없음'}."]

    debut = clean_year(char.get("데뷔 연도"))
    if debut:
        parts.append(f"데뷔 연도: {debut}년.")

    for label, key in (
        ("성격", "성격(한국어)"),
        ("취미", "취미(한국어)"),
        ("소개 프로필", "프로필(한국어)"),
    ):
        value = clean(char.get(key))
        if value:
            parts.append(f"{label}: {value.rstrip('.')}.")

    return " ".join(parts)


# -------------------------------------------------------------------
# 생일 월 (소울메이트 매칭 점수용)
#   1순위: 캐릭터 JSON 안의 '생일' 필드, 2순위: data/bday.json
#   bday.json 은 아래 형태를 모두 읽는다.
#     {"이름": "11월 1일"} / [{"이름": "...", "생일": "11월 1일"}] / {"11월": ["이름", ...]}
#   날짜 형식은 '11월 1일', '2001-11-01', '11/01'(월/일 순서 가정), 'November 1', 숫자 11 을 읽는다.
# -------------------------------------------------------------------
_MONTH_NAMES = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_NAME_HINTS = ("공식명(한국어)", "공식명", "이름", "name", "캐릭터", "character")
_DATE_HINTS = ("생일", "birth", "bday", "date", "month", "월")
_ID_HINTS = ("공식 캐릭터 id", "char_id", "id")


def _valid_month(n: int):
    return n if 1 <= n <= 12 else None


def parse_month(value):
    """다양한 생일 표기에서 월(1~12)을 꺼낸다. 못 읽으면 None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return _valid_month(int(value)) if float(value) == int(value) else None
    s = str(value).strip()
    if not s or s.lower() in ("nan", "none"):
        return None
    m = re.search(r"(\d{1,2})\s*월", s)
    if m:
        return _valid_month(int(m.group(1)))
    m = re.search(r"\d{4}\s*[-./]\s*(\d{1,2})\s*[-./]\s*\d{1,2}", s)  # 2001-11-01
    if m:
        return _valid_month(int(m.group(1)))
    m = re.search(r"(?<!\d)(\d{1,2})\s*[-./]\s*\d{1,2}(?!\d)", s)  # 11/01 (월/일 순서 가정)
    if m:
        return _valid_month(int(m.group(1)))
    low = s.lower()
    for name, num in _MONTH_NAMES.items():
        if re.search(rf"\b{name}\b", low):
            return num
    if s.isdigit():
        return _valid_month(int(s))
    return None


def _norm(key) -> str:
    return re.sub(r"\s+", "", str(key)).lower()


def _find_key(d: dict, hints, exclude=None):
    for hint in hints:
        for k in d:
            if k != exclude and hint in str(k).lower():
                return k
    return None


def _records_from(data) -> list[tuple]:
    """bday.json 을 (이름 또는 ID, 날짜값) 목록으로 푼다."""
    out = []
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, (str, int, float)):  # {"이름": "11월 1일"}
                out.append((k, v))
            elif isinstance(v, list):  # {"11월": ["이름", ...]} / {"11": [{"name": ...}]}
                for e in v:
                    if isinstance(e, str):
                        out.append((e, k))
                    elif isinstance(e, dict):
                        nk = _find_key(e, _NAME_HINTS)
                        if nk:
                            out.append((e[nk], k))
            elif isinstance(v, dict):  # {"이름": {"생일": "11월 1일"}}
                dk = _find_key(v, _DATE_HINTS)
                if dk:
                    out.append((k, v[dk]))
    elif isinstance(data, list):
        for e in data:
            if not isinstance(e, dict):
                continue
            nk = _find_key(e, _NAME_HINTS)
            dk = _find_key(e, _DATE_HINTS, exclude=nk)
            ik = _find_key(e, _ID_HINTS, exclude=nk)
            if dk is None:
                continue
            if nk:
                out.append((e[nk], e[dk]))
            if ik:
                out.append((e[ik], e[dk]))
    return out


@lru_cache(maxsize=1)
def _bday_map() -> dict:
    path = next((p for p in config.BDAY_PATHS if os.path.exists(p)), None)
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return {}
    result = {}
    for key, val in _records_from(data):
        month = parse_month(val)
        if month:
            result[_norm(key)] = month
    return result


def get_birth_month(char: dict):
    """캐릭터의 생일 월(1~12). 정보가 없으면 None."""
    for k, v in char.items():
        if any(h in str(k).lower() for h in ("생일", "birth", "bday")):
            month = parse_month(v)
            if month:
                return month
    bmap = _bday_map()
    for key in (char_name(char), char_id(char)):
        if key and _norm(key) in bmap:
            return bmap[_norm(key)]
    return None


def characters_with_birth_month(month: int) -> list[dict]:
    return [c for c in load_characters() if char_name(c) and get_birth_month(c) == month]


def has_birthday_data() -> bool:
    return any(get_birth_month(c) for c in load_characters())


if __name__ == "__main__":
    chars = load_characters()
    print(f"총 {len(chars)}개 캐릭터 데이터 로드 완료!")
    print("\n--- 첫 번째 캐릭터 색인 텍스트 ---")
    print(make_character_text(chars[0]))

    covered = [(char_name(c), get_birth_month(c)) for c in chars if get_birth_month(c)]
    print(f"\n--- 생일 월 정보: {len(covered)}/{len(chars)}명 ---")
    for name, month in covered[:5]:
        print(f"  {name}: {month}월")
    if not covered:
        print("  생일 데이터를 못 읽었어요. data/bday.json 의 구조(앞부분 몇 줄)를 확인해 주세요.")
