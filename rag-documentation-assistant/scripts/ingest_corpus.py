"""Standalone CLI script to ingest the local documentation corpus into ChromaDB."""

import argparse
from pathlib import Path
import sys

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.ingestion import create_ingestion_pipeline


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Ingest technical documentation corpus into ChromaDB."
    )
    parser.add_argument(
        "--corpus-dir",
        default=settings.corpus_dir,
        help="Directory containing documentation files (.md, .txt, .html, .pdf).",
    )
    args = parser.parse_args()

    pipeline = create_ingestion_pipeline(settings=settings)
    results = pipeline.ingest_directory(args.corpus_dir)

    if not results:
        print(f"No supported documents found in: {args.corpus_dir}")
        return

    total_chunks = sum(item["chunks_indexed"] for item in results)
    print(f"Ingested {len(results)} document(s), {total_chunks} total chunk(s):")
    for item in results:
        print(
            f"  - {item['source']} ({item['source_type']}): "
            f"{item['chunks_indexed']} chunks [doc_id={item['doc_id']}]"
        )


if __name__ == "__main__":
    main()
