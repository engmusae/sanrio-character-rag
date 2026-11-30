"""LLM / 임베딩 클라이언트. import 시점에는 아무것도 만들지 않고(키가 없어도 import 가능), 쓸 때 만든다."""
import json
import re
from functools import lru_cache

from modules import config


class MissingKeyError(RuntimeError):
    """GMS_KEY(또는 OPENAI_API_KEY)가 설정되지 않았을 때"""


def require_key() -> str:
    if not config.GMS_KEY:
        raise MissingKeyError("GMS_KEY가 설정되지 않았습니다. .env 파일을 확인하세요.")
    return config.GMS_KEY


@lru_cache(maxsize=1)
def get_llm():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=config.CHAT_MODEL,
        api_key=require_key(),
        base_url=config.GMS_BASE_URL,
        temperature=0.3,
    )


@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=config.EMBED_MODEL,
        api_key=require_key(),
        base_url=config.GMS_BASE_URL,
    )


def ask_llm(prompt: str) -> str:
    return get_llm().invoke(prompt).content


def parse_json_list(text: str) -> list:
    """LLM 응답에서 JSON 배열만 안전하게 꺼낸다. 실패하면 빈 리스트."""
    if not text:
        return []
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []
