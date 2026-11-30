"""Vector Store 영역: 컬렉션 생성/조회, 청킹, 색인.

컬렉션 2개
- sanrio_meta : 캐릭터 1명 = 청크 1개. ID = 캐릭터 ID (재실행해도 덮어쓰기만 일어남)
- sanrio_wiki : 위키 청크.            ID = "캐릭터ID:문서ID:순번" (캐릭터마다 같은 문서를 모아도 안 덮어씀)

색인하기:  python -m modules.vector_store          (재실행해도 건수 불변)
처음부터:  python -m modules.vector_store --reset  (예전에 ID 없이 만든 중복 데이터를 비울 때 1회)
"""
import datetime
import sys

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from modules import config
from modules.clients import get_embeddings
from modules.data_loader import (
    char_id,
    char_name,
    clean_year,
    load_characters,
    make_character_text,
    official_url,
)


def _store(collection: str, embed: bool = True) -> Chroma:
    """embed=False 면 임베딩 없이(=API 키 없이) 건수 조회/ID 조회만 가능한 핸들."""
    return Chroma(
        collection_name=collection,
        embedding_function=get_embeddings() if embed else None,
        persist_directory=config.VECTOR_DB_DIR,
    )


def get_meta_store() -> Chroma:
    return _store(config.META_COLLECTION)


def get_wiki_store() -> Chroma:
    return _store(config.WIKI_COLLECTION)


def count_collection(collection: str) -> int:
    try:
        return _store(collection, embed=False)._collection.count()
    except Exception:
        return 0


# -------------------------------------------------------------------
# RAG 1: 메타데이터 색인 (F2001, F2002)
# -------------------------------------------------------------------
def build_meta_documents(characters: list[dict]) -> tuple[list[Document], list[str]]:
    docs, ids, seen = [], [], set()
    for char in characters:
        if not char_name(char):
            continue
        cid = char_id(char)
        n = 2
        while cid in seen:  # 혹시 ID가 겹치면 구분
            cid = f"{char_id(char)}-{n}"
            n += 1
        seen.add(cid)
        docs.append(
            Document(
                page_content=make_character_text(char),
                metadata={
                    "char_id": cid,
                    "name": char_name(char),
                    "debut": clean_year(char.get("데뷔 연도")),
                    "type": "메타데이터",
                    "url": official_url(char),
                },
            )
        )
        ids.append(cid)
    return docs, ids


def index_meta(characters: list[dict] | None = None, reset: bool = False) -> int:
    """메타데이터를 색인하고 저장된 청크 수를 돌려준다. ID 고정이라 여러 번 실행해도 건수가 늘지 않는다."""
    characters = characters if characters is not None else load_characters()
    store = get_meta_store()
    if reset:
        store.delete_collection()
        store = get_meta_store()
    docs, ids = build_meta_documents(characters)
    store.add_documents(docs, ids=ids)  # ID가 같으면 덮어쓰기(upsert)
    return store._collection.count()


def get_meta_doc(cid: str):
    """캐릭터 ID로 메타데이터 청크 1개를 꺼낸다. (본문, 메타데이터) 또는 None. API 키 불필요."""
    try:
        res = _store(config.META_COLLECTION, embed=False).get(ids=[cid])
    except Exception:
        return None
    if res and res.get("ids"):
        return res["documents"][0], res["metadatas"][0]
    return None


# -------------------------------------------------------------------
# RAG 2: 위키 문서 색인 (F2005)
# -------------------------------------------------------------------
def wiki_page_indexed(cid: str, pageid) -> bool:
    try:
        res = _store(config.WIKI_COLLECTION, embed=False).get(
            where={"$and": [{"char_id": cid}, {"pageid": str(pageid)}]}, limit=1
        )
    except Exception:
        return False
    return bool(res and res.get("ids"))


def index_wiki_page(char: dict, title: str, url: str, pageid, content: str) -> int:
    """위키 문서 1개를 청킹해 sanrio_wiki 에 색인한다. 청크 크기/중복은 config 에서 조정."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_text(content)
    cid = char_id(char)
    today = datetime.date.today().isoformat()
    docs = [
        Document(
            page_content=chunk,
            metadata={
                "char_id": cid,
                "char_name": char_name(char),
                "title": title,
                "url": url,
                "pageid": str(pageid),
                "type": "위키백과",
                "collected_at": today,
            },
        )
        for chunk in chunks
    ]
    ids = [f"{cid}:{pageid}:{i}" for i in range(len(chunks))]
    if docs:
        get_wiki_store().add_documents(docs, ids=ids)
    return len(docs)


if __name__ == "__main__":
    n = index_meta(reset="--reset" in sys.argv)
    print(f"🎉 메타데이터 색인 완료: 컬렉션 '{config.META_COLLECTION}' 에 {n}건 저장됨")
