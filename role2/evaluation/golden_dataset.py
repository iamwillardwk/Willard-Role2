"""
evaluation/golden_dataset.py
-----------------------------
Loads and validates the golden test set from data/golden_test_set/queries.json.

The golden test set is the FOUNDATION of all evaluation in Role 2.
Every metric you compute — Precision@k, Recall@k, faithfulness — is
measured against this set of 15 manually-labelled queries.

Build it in Week 2. Every result you record depends on it.
"""

from __future__ import annotations
import json
import os
from dataclasses import dataclass

from utils.logger import get_logger

log = get_logger(__name__)

_DEFAULT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "golden_test_set", "queries.json"
)


@dataclass
class GoldenQuery:
    """A single labelled query in the golden test set."""
    id: str
    query: str
    relevant_sections: list[str]   # STG section names that should be retrieved
    notes: str = ""

    # After Role 1 confirms chunk IDs, populate this field:
    relevant_chunk_ids: set[str] = None  # type: ignore

    def __post_init__(self):
        if self.relevant_chunk_ids is None:
            self.relevant_chunk_ids = set()


def load_golden_dataset(path: str | None = None) -> list[GoldenQuery]:
    """
    Load the golden test set from JSON.

    Args:
        path: Path to the queries.json file. Defaults to the standard location.

    Returns:
        List of GoldenQuery objects.

    NOTE: After Role 1 (Athuman) confirms the chunk IDs in ChromaDB, you
    must map relevant_sections → relevant_chunk_ids for each query.
    Use map_sections_to_chunk_ids() below.
    """
    path = path or _DEFAULT_PATH
    path = os.path.abspath(path)

    log.info(f"Loading golden test set from: {path}")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    queries = [
        GoldenQuery(
            id=item["id"],
            query=item["query"],
            relevant_sections=item["relevant_sections"],
            notes=item.get("notes", ""),
        )
        for item in raw
    ]
    log.info(f"Loaded {len(queries)} golden queries.")
    return queries


def map_sections_to_chunk_ids(
    queries: list[GoldenQuery],
    section_to_ids: dict[str, list[str]],
) -> list[GoldenQuery]:
    """
    Populate relevant_chunk_ids by mapping section names to Chroma chunk IDs.

    Call this ONCE after coordinating with Role 1 (Athuman) to get the
    mapping from STG section names to ChromaDB chunk IDs.

    Args:
        queries:         Loaded golden queries.
        section_to_ids:  Dict like {"Malaria — Uncomplicated": ["chunk_001", "chunk_002"], ...}
                         Obtain this from Role 1.

    Returns:
        Updated queries with relevant_chunk_ids populated.
    """
    for q in queries:
        ids: set[str] = set()
        for section in q.relevant_sections:
            chunk_ids = section_to_ids.get(section, [])
            if not chunk_ids:
                log.warning(
                    f"Query {q.id}: section '{section}' not found in mapping. "
                    f"Coordinate with Role 1 (Athuman) to confirm the section name."
                )
            ids.update(chunk_ids)
        q.relevant_chunk_ids = ids
    return queries


def validate_dataset(queries: list[GoldenQuery]) -> bool:
    """Check that all queries have at least one relevant chunk ID mapped."""
    issues = []
    for q in queries:
        if not q.relevant_chunk_ids:
            issues.append(f"  Query {q.id} ('{q.query[:40]}') has no relevant_chunk_ids.")
    if issues:
        log.warning(
            "Golden dataset validation failed — unmapped queries:\n" + "\n".join(issues)
        )
        return False
    log.info("Golden dataset validated — all queries have relevant chunk IDs.")
    return True