"""Project validated DoclingDocument exports into existing RAG rows and graphs.

The host supplies source identity, parser and current authorized revision. No
permissions are read from document content. Never expose the backing store.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from .citation_graph import ChangeClosureGraph, Node
from .namespace import check_namespace
from .nemo_retriever import chunk_identity, content_hash
from .retrieve import hybrid_search


@dataclass(frozen=True)
class Source:
    namespace: str
    document: str
    revision: str
    parser: str

    def __post_init__(self):
        if not all(
            isinstance(v, str) and v.strip()
            for v in (self.namespace, self.document, self.revision, self.parser)
        ) or not re.fullmatch("[0-9a-f]{64}", self.revision):
            raise ValueError("missing or invalid document binding")

    @property
    def key(self):
        return content_hash(
            json.dumps([self.namespace, self.document, self.revision, self.parser])
        )


def _boxes(doc, item):
    result = []
    for loc in item["prov"]:
        n = loc["page_no"]
        if type(n) is not int or n < 1:
            raise ValueError("invalid page")
        size = doc["pages"][str(n)]["size"]
        b = loc["bbox"]
        left, right, top, bottom = (b[k] for k in ("l", "r", "t", "b"))
        w, h = size["width"], size["height"]
        if not all(
            type(v) in (int, float) and math.isfinite(v)
            for v in (left, right, top, bottom, w, h)
        ):
            raise ValueError("non-finite location")
        if b["coord_origin"] == "BOTTOMLEFT":
            top, bottom = h - top, h - bottom
        elif b["coord_origin"] != "TOPLEFT":
            raise ValueError("unsupported coordinate system")
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            raise ValueError("outside page")
        result.append(
            dict(page=n, bbox=[left, top, right, bottom], origin="TOPLEFT", size=[w, h])
        )
    if not result:
        raise ValueError("missing provenance")
    return result


def _table(data):
    nr, nc = data["num_rows"], data["num_cols"]
    if (
        type(nr) is not int
        or type(nc) is not int
        or min(nr, nc) < 1
        or nr * nc > 100_000
    ):
        raise ValueError("invalid table size")
    rows = [[] for _ in range(nr)]
    occupied = set()
    for cell in data["table_cells"]:
        r, s, c, d = (
            cell[k + "_offset_idx"]
            for k in ("start_row", "end_row", "start_col", "end_col")
        )
        if not all(type(v) is int for v in (r, s, c, d)) or not (
            0 <= r < s <= nr and 0 <= c < d <= nc
        ):
            raise ValueError("invalid cell span")
        text = cell["text"]
        if not isinstance(text, str) or len(text) > 8192:
            raise ValueError("invalid cell")
        for i in range(r, s):
            for j in range(c, d):
                if (i, j) in occupied:
                    raise ValueError("overlapping cells")
                occupied.add((i, j))
            rows[i].append((c, cell))
    if len(occupied) != nr * nc:
        raise ValueError("sparse table")
    headers = []
    prior_header = False
    for n, values in enumerate(rows):
        cells = [cell for _, cell in sorted(values)]
        flags = {
            bool(cell.get("column_header")) for cell in cells if cell["text"].strip()
        }
        if len(flags) > 1:
            raise ValueError("ambiguous column headers")
        columns = [""] * nc
        for cell in cells:
            columns[cell["start_col_offset_idx"]] = cell["text"]
        line = " | ".join(columns)
        if not line.strip(" |"):
            continue
        is_header = True in flags
        if is_header and not prior_header:
            headers.clear()
        if is_header and len(headers) >= 32:
            raise ValueError("header depth")
        yield (
            line,
            dict(row=n, cells=cells, header_rows=[h[0] for h in headers]),
            "\n".join(h[1] for h in headers),
        )
        if is_header:
            headers.append((n, line))
        prior_header = is_header


def layout_rows(doc, source):
    """Use body order, never lexical order of JSON keys. Keep raw evidence separate."""
    if doc.get("schema_name") != "DoclingDocument":
        raise ValueError("not a structured export")
    stack = [(x, None, None) for x in reversed(doc["body"]["children"])]
    headings = []
    seen = set()
    order = 0
    total = 0
    while stack:
        entry, parent, wrapper = stack.pop()
        ref = entry["$ref"]
        m = re.fullmatch(r"#/(texts|tables|pictures|groups)/([0-9]{1,7})", ref)
        if not m or ref in seen or len(seen) >= 50000:
            raise ValueError("invalid or repeated reference")
        seen.add(ref)
        kind, index = m.groups()
        item = doc[kind][int(index)]
        if item["self_ref"] != ref:
            raise ValueError("dangling reference")
        label = item.get("label")
        inline = (
            kind == "groups" and label == "inline"
            and wrapper is not None and parent == wrapper
        )
        if inline and item.get("parent", {}).get("$ref") != parent:
            raise ValueError("invalid inline parent")
        container = (
            kind == "texts" and label in ("text", "caption")
            and item.get("text") == item.get("orig") == ""
        )
        context_box = ref if container else wrapper if inline else None
        stack.extend(
            (child, ref, context_box) for child in reversed(item.get("children", []))
        )
        if kind in ("groups", "pictures"):
            continue
        inherited = {}
        if (
            wrapper and parent.startswith("#/groups/") and kind == "texts"
            and item["prov"] == [] and label in ("text", "formula")
            and item.get("parent", {}).get("$ref") == parent
        ):
            boxes = _boxes(doc, doc["texts"][int(wrapper.split("/")[-1])])
            if len(boxes) != 1:
                raise ValueError("ambiguous inline location")
            inherited = {"location_source": wrapper}
        else:
            boxes = _boxes(doc, item)
        label = item["label"]
        if label in ("section_header", "title"):
            level = item.get("level", 1) if label != "title" else 0
            if type(level) is not int or not 0 <= level <= 32:
                raise ValueError("invalid heading")
            while headings and headings[-1][0] >= level:
                headings.pop()
        if kind == "tables":
            parts = _table(item["data"])
        else:
            text = item["text"]
            # Docling may wrap a group in an empty text or caption node.
            # Its children are already queued. Only descendants supply evidence.
            children = item.get("children")
            if (
                container
                and isinstance(children, list)
                and children
                and all(
                    re.fullmatch(r"#/groups/[0-9]{1,7}", child["$ref"])
                    for child in children
                )
            ):
                continue
            if not isinstance(text, str) or not text.strip():
                raise ValueError("missing text")
            parts = [(text, dict(original=item.get("orig", text)), "")]
        header_ids = {}
        for evidence, extra, header in parts:
            context = [h[1] for h in headings]
            text = "\n".join([*context, *([header] if header else []), evidence])
            total += len(text)
            if len(text) > 16384 or total > 4_000_000:
                raise ValueError("layout text budget exceeded")
            key = chunk_identity(source.key, json.dumps([ref, extra.get("row"), text]))
            meta = dict(
                source=source.document,
                revision=source.revision,
                parser=source.parser,
                namespace=source.namespace,
                element=ref,
                label=label,
                locations=boxes,
                headings=context,
                parents=[h[2] for h in headings]
                + [header_ids[i] for i in extra.get("header_rows", [])],
                evidence=evidence,
                **inherited,
                **extra,
            )
            yield dict(
                id=key,
                document_id=source.key,
                chunk_index=order,
                text=text,
                content_hash=content_hash(text),
                metadata=meta,
            )
            if "row" in extra:
                header_ids[extra["row"]] = key
            order += 1
            if label in ("section_header", "title"):
                headings.append((level, evidence, key))


def _authorize(store, source, current):
    if not store.namespace:
        raise PermissionError("structured retrieval requires a scoped store")
    check_namespace(store.namespace, source.namespace)
    if current(source.namespace, source.document) != source:
        raise PermissionError("source unavailable or changed")


def index_layout(store, source, doc, current):
    """Index a single immutable conversion in a caller-owned scoped store."""
    _authorize(store, source, current)
    rows = list(layout_rows(doc, source))
    if not rows:
        raise ValueError("no citable evidence")
    vectors = store.embedder.encode([x["text"] for x in rows])
    for row, vector in zip(rows, vectors, strict=True):
        row["embedding"] = vector
    _authorize(store, source, current)
    store.add_chunks(rows)
    store.prune_document(source.key, [x["id"] for x in rows])
    store.reindex_fts()
    return len(rows)


def search_layout(store, source, query, current, *, limit=8, reranker=None):
    _authorize(store, source, current)
    hits = hybrid_search(
        store,
        query,
        limit=limit,
        document_ids=[source.key],
        namespace=source.namespace,
        reranker=reranker,
    )
    _authorize(store, source, current)
    for hit in hits:
        m = hit["metadata"]
        if hit["document_id"] != source.key or (
            m["namespace"],
            m["source"],
            m["revision"],
            m["parser"],
        ) != (source.namespace, source.document, source.revision, source.parser):
            raise PermissionError("out-of-scope result")
    return hits


def layout_graph(store, source, doc, current):
    _authorize(store, source, current)
    rows = list(layout_rows(doc, source))
    graph = ChangeClosureGraph(
        [Node(r["id"], r["metadata"]["evidence"]) for r in rows],
        {r["id"]: r["metadata"]["parents"] for r in rows},
        namespace=source.namespace,
    )
    _authorize(store, source, current)
    return graph
