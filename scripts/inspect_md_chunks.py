import argparse
import json
import os
from pathlib import Path
from datetime import datetime

from rag.vector_store import VectorStoreService
from utils.path_tool import get_abs_path
from utils.config_handler import chroma_config
from utils.file_handler import get_file_md5_hex


DEFAULT_MD_PATH = "data/VR头显手册.md"


def resolve_md_path(input_path: str) -> str:
    candidate = Path(input_path)
    if candidate.is_absolute():
        return str(candidate)
    return get_abs_path(str(candidate))


def _md5_in_store(md5_hex: str) -> bool:
    md5_store_path = get_abs_path(chroma_config["md5_hex_store"])
    if not os.path.exists(md5_store_path):
        return False
    with open(md5_store_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if parts[0] == md5_hex:
                return True
    return False


def _append_md5(md5_hex: str, source_filename: str | None = None) -> None:
    md5_store_path = get_abs_path(chroma_config["md5_hex_store"])
    os.makedirs(os.path.dirname(md5_store_path), exist_ok=True)
    src = source_filename if source_filename is not None else "unknown"
    entry = f"{md5_hex}\t{datetime.utcnow().isoformat()}\t{src}\n"
    # Note: store MD5, timestamp (UTC ISO) and the source filename for traceability.
    with open(md5_store_path, "a", encoding="utf-8") as f:
        f.write(entry)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chunk a markdown file and print each chunk length and metadata."
    )
    parser.add_argument(
        "md_path",
        nargs="?",
        default=DEFAULT_MD_PATH,
        help="Path to markdown file (absolute or project-relative). Defaults to data/VR头显手册.md",
    )
    parser.add_argument("--ingest", action="store_true", help="Also ingest chunks into Chroma")
    parser.add_argument("--force", action="store_true", help="Force ingest even if MD5 exists in store")
    args = parser.parse_args()

    md_path = resolve_md_path(args.md_path)

    if not os.path.exists(md_path):
        print(f"[ERROR] File not found: {md_path}")
        return 1

    if not md_path.lower().endswith(".md"):
        print(f"[ERROR] Not a markdown file: {md_path}")
        return 1

    service = VectorStoreService()
    chunks = service.chunk_markdown_file(md_path)

    print(f"File: {md_path}")
    print(f"Total chunks: {len(chunks)}")
    print("=" * 100)

    for i, chunk in enumerate(chunks, start=1):
        content_length = len(chunk.page_content)
        metadata = json.dumps(chunk.metadata, ensure_ascii=False, indent=2)

        print(f"[{i}] length={content_length}")
        print("metadata=")
        print(metadata)
        print("-" * 100)

    if args.ingest:
        print("Starting ingest to Chroma...")
        md5_hex = get_file_md5_hex(md_path)
        if md5_hex is None:
            print("[ERROR] Failed to compute MD5 for file. Aborting ingest.")
            return 1

        if _md5_in_store(md5_hex) and not args.force:
            print(f"[SKIP] MD5 {md5_hex} already in store. Use --force to re-ingest.")
            return 0

        # Attach file_md5 to each chunk metadata
        for doc in chunks:
            meta = dict(doc.metadata or {})
            meta["file_md5"] = md5_hex
            doc.metadata = meta

        # Derive collection name from configured base + file stem
        base = chroma_config.get("collection_name", "agent")
        stem = Path(md_path).stem
        collection_name = f"{base}_{stem}"

        # Add documents to chroma through unified service path (allows collection override)
        service.add_documents_to_store(chunks, collection_name=collection_name)

        # Record md5 to prevent future duplicates (with timestamp and trace)
        _append_md5(md5_hex, os.path.basename(md_path))

        print(f"Ingested {len(chunks)} chunks to Chroma (collection={collection_name}) and recorded MD5 {md5_hex}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
