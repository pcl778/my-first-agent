"""Local Markdown ingestion for the CXSim corpus."""

import re
from collections.abc import Iterable
from datetime import date
from graphlib import TopologicalSorter
from pathlib import Path

import yaml

from ..schemas import DocumentChunk, DocumentMeta


class _FrontmatterLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        if any(key.tag == "tag:yaml.org,2002:merge" for key, _ in node.value):
            raise ValueError("frontmatter fields must be explicit")
        fields = super().construct_mapping(node, deep=deep)
        if len(fields) != len(node.value):
            raise ValueError("duplicate frontmatter key")
        return fields


def parse_document(path: Path) -> tuple[DocumentMeta, str]:
    source = path.read_text(encoding="utf-8-sig")
    match = re.match(r"---\n(.*?)^---[ \t]*(?:\n|$)", source, re.MULTILINE | re.DOTALL)
    if not match:
        raise ValueError(f"{path}: missing frontmatter")
    try:
        fields = yaml.load(match[1], Loader=_FrontmatterLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML") from exc
    if not fields or not isinstance(fields, dict):
        raise ValueError(f"{path}: expected a frontmatter mapping")
    missing = DocumentMeta.model_fields.keys() - fields.keys()
    if missing:
        raise ValueError(f"{path}: missing fields {sorted(missing)}")
    return DocumentMeta.model_validate(fields), source[match.end() :]


def validate_corpus(docs: Iterable[DocumentMeta]) -> None:
    by_id = {}
    graph = TopologicalSorter()
    for doc in docs:
        if doc.doc_id in by_id:
            raise ValueError(f"duplicate doc_id: {doc.doc_id}")
        by_id[doc.doc_id] = doc
        if doc.supersedes:
            graph.add(doc.doc_id, doc.supersedes)
    graph.prepare()  # CycleError is a ValueError.
    for doc in by_id.values():
        if not doc.supersedes:
            continue
        prev = by_id.get(doc.supersedes)
        if prev is None or prev.policy_id != doc.policy_id:
            raise ValueError(f"{doc.doc_id}: invalid predecessor {doc.supersedes}")
        if prev.effective_to != doc.effective_date:
            raise ValueError(f"{doc.doc_id}: non-contiguous effective dates")


def is_effective_on(meta: DocumentMeta, business_date: date) -> bool:
    return meta.effective_date <= business_date and (
        meta.effective_to is None or business_date < meta.effective_to
    )


def chunk_document(meta: DocumentMeta, body: str) -> list[DocumentChunk]:
    """Keep each section verbatim. Line numbers are relative to the Markdown body."""
    lines = body.splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if line.startswith("## ")]
    if not starts or not body.strip():
        raise ValueError(f"{meta.doc_id}: missing section")
    chunks = []
    for number, heading in enumerate(starts, 1):
        start = heading if number > 1 else 0
        end = starts[number] if number < len(starts) else len(lines)
        section = lines[heading][3:].strip()
        if not section or not "".join(lines[heading + 1 : end]).strip():
            raise ValueError(f"{meta.doc_id}: empty section at line {heading + 1}")
        chunks.append(
            DocumentChunk(
                chunk_id=f"{meta.doc_id}#{number}",
                meta=meta,
                section=section,
                location=f"{meta.doc_id}.md:body:L{start + 1}-L{end}",
                text="".join(lines[start:end]),
            )
        )
    return chunks


def load_corpus(corpus_dir: Path) -> tuple[list[DocumentMeta], list[DocumentChunk]]:
    parsed = [
        parse_document(path)
        for path in sorted(corpus_dir.glob("*.md"))
        if path.is_file() and not path.is_symlink()
    ]
    docs = [meta for meta, _ in parsed]
    validate_corpus(docs)
    return docs, [
        chunk for meta, body in parsed for chunk in chunk_document(meta, body)
    ]
