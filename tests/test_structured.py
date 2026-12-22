from dataclasses import replace

import pytest

from redevops_rag.store import Store
from redevops_rag.structured import (
    Source,
    index_layout,
    layout_graph,
    layout_rows,
    search_layout,
)


class Encoder:
    dim = 2

    def encode(self, texts):
        return [[1.0, float("harbor" in text.lower())] for text in texts]


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setattr(Store, "_load_fts", lambda self: False)
    s = Store(Encoder(), namespace="red")
    yield s
    s.close()


@pytest.fixture
def doc():
    def item(key, label, page=1, **data):
        return dict(
            self_ref=key,
            label=label,
            prov=[
                dict(
                    page_no=page,
                    bbox=dict(l=3, t=70, b=60, r=92, coord_origin="BOTTOMLEFT"),
                )
            ],
            **data,
        )

    def cell(text, row, start, end):
        return dict(
            text=text,
            column_header=not row,
            start_row_offset_idx=row,
            end_row_offset_idx=row + 1,
            start_col_offset_idx=start,
            end_col_offset_idx=end,
        )

    texts = [
        item("#/texts/0", "title", text="Order"),
        item("#/texts/1", "section_header", level=1, text="Payments"),
        item("#/texts/2", "formula", text=r"\sum_i x_i", orig="formula"),
    ]
    table = item(
        "#/tables/0",
        "table",
        2,
        data=dict(
            num_rows=2,
            num_cols=2,
            table_cells=[
                cell("Balance (USD)", 0, 0, 2),
                cell("Harbor", 1, 0, 1),
                cell("(12.45)", 1, 1, 2),
            ],
        ),
    )
    return dict(
        schema_name="DoclingDocument",
        texts=texts,
        tables=[table],
        body=dict(children=[{"$ref": r["self_ref"]} for r in [*texts, table]]),
        pages={str(k): dict(size=dict(width=100, height=100)) for k in (1, 2)},
    )


SRC = Source("red", "statement", "a" * 64, "test")


def test_heading_formula_and_table(doc, store):
    rows = list(layout_rows(doc, SRC))
    assert rows[2]["metadata"]["evidence"] == r"\sum_i x_i"
    meta = rows[-1]["metadata"]
    assert meta["headings"] == ["Order", "Payments"]
    assert meta["evidence"] == "Harbor | (12.45)"
    assert "Balance (USD)" in rows[-1]["text"] and "Balance" not in meta["evidence"]
    assert meta["cells"][1]["text"] == "(12.45)"
    assert meta["locations"][0]["page"] == 2 and meta["locations"][0]["bbox"] == [
        3,
        30,
        92,
        40,
    ]
    current = lambda *_: SRC
    graph = layout_graph(store, SRC, doc, current)
    assert graph.cites[rows[-1]["id"]] == {rows[0]["id"], rows[1]["id"], rows[3]["id"]}
    assert index_layout(store, SRC, doc, current) == 5
    assert index_layout(store, SRC, doc, current) == store.count() == 5
    hits = search_layout(store, SRC, "Harbor", current)
    assert hits[0]["metadata"] == meta


def test_scope_and_revision(doc, store):
    for source in (
        SRC,
        replace(SRC, revision="b" * 64),
        replace(SRC, document="other"),
    ):
        index_layout(store, source, doc, lambda *_: source)
    current = lambda *_: SRC
    assert {h["document_id"] for h in search_layout(store, SRC, "Harbor", current)} == {
        SRC.key
    }
    for changed in (None, replace(SRC, parser="old"), replace(SRC, revision="b" * 64)):
        with pytest.raises(PermissionError):
            search_layout(store, SRC, "Harbor", lambda *_: changed)
    with pytest.raises(PermissionError):
        index_layout(store, replace(SRC, namespace="blue"), doc, current)
    replies = iter((SRC, None))
    with pytest.raises(PermissionError):
        search_layout(store, SRC, "Harbor", lambda *_: next(replies))


@pytest.mark.parametrize("case", ["page", "coord", "duplicate", "cell", "empty"])
def test_invalid_layout(doc, case, store):
    if case == "page":
        doc["texts"][0]["prov"][0]["page_no"] = 0
    if case == "coord":
        doc["texts"][0]["prov"][0]["bbox"]["t"] = float("nan")
    if case == "duplicate":
        doc["body"]["children"] *= 2
    if case == "cell":
        doc["tables"][0]["data"]["table_cells"] *= 2
    if case == "empty":
        doc["texts"][0]["prov"] = []
    with pytest.raises(ValueError):
        index_layout(store, SRC, doc, lambda *_: SRC)
    assert not store.count()


def test_repeated_header_scopes_and_sparse_rejection(doc):
    data = doc["tables"][0]["data"]
    data["num_rows"] = 4
    more = [
        dict(
            x,
            start_row_offset_idx=x["start_row_offset_idx"] + 2,
            end_row_offset_idx=x["end_row_offset_idx"] + 2,
        )
        for x in data["table_cells"]
    ]
    more[0]["text"] = "Amount EUR"
    data["table_cells"].extend(more)
    rows = list(layout_rows(doc, SRC))
    assert "EUR" not in rows[-3]["text"] and "USD" not in rows[-1]["text"]
    assert rows[-1]["metadata"]["header_rows"] == [2]
    assert rows[-2]["id"] in rows[-1]["metadata"]["parents"]
    data["table_cells"].pop()
    with pytest.raises(ValueError, match="sparse"):
        list(layout_rows(doc, SRC))


def test_ending_header_limit(doc):
    data = doc["tables"][0]["data"]
    data["num_rows"] = 33
    data["table_cells"] = [
        dict(data["table_cells"][0], start_row_offset_idx=n, end_row_offset_idx=n + 1)
        for n in range(33)
    ]
    with pytest.raises(ValueError, match="depth"):
        list(layout_rows(doc, SRC))


@pytest.mark.parametrize("label", ["text", "caption"])
def test_empty_group_parent_preserves_child_citations(doc, label):
    expected = list(layout_rows(doc, SRC))
    refs = doc["body"]["children"]
    doc["groups"] = [dict(self_ref="#/groups/0", children=[refs[2]])]
    parent = dict(doc["texts"][2], self_ref="#/texts/3", label=label, text="", orig="")
    parent["children"] = [{"$ref": "#/groups/0"}]
    doc["texts"].append(parent)
    refs[2] = {"$ref": parent["self_ref"]}
    assert list(layout_rows(doc, SRC)) == expected
    parent["orig"] = "lost content"
    with pytest.raises(ValueError, match="missing text"):
        list(layout_rows(doc, SRC))
    parent.update(orig="", children=[])
    with pytest.raises(ValueError, match="missing text"):
        list(layout_rows(doc, SRC))


def test_inline_formula_uses_explicit_parent_box_only(doc):
    leaf = doc["texts"][2]
    parent = dict(leaf, self_ref="#/texts/3", label="text", text="", orig="")
    parent["children"] = [{"$ref": "#/groups/0"}]
    doc["texts"].append(parent)
    leaf.update(prov=[], parent={"$ref": "#/groups/0"})
    doc["groups"] = [
        dict(self_ref="#/groups/0", label="inline", parent={"$ref": "#/texts/3"},
             children=[{"$ref": "#/texts/2"}])
    ]
    doc["body"]["children"][2] = {"$ref": "#/texts/3"}
    meta = list(layout_rows(doc, SRC))[2]["metadata"]
    assert meta["location_source"] == "#/texts/3"
    assert meta["locations"][0]["page"] == 1
    leaf["parent"]["$ref"] = "#/groups/1"
    with pytest.raises(ValueError, match="missing provenance"):
        list(layout_rows(doc, SRC))
    leaf["parent"]["$ref"] = "#/groups/0"
    doc["groups"][0]["parent"]["$ref"] = "#/texts/0"
    with pytest.raises(ValueError, match="invalid inline parent"):
        list(layout_rows(doc, SRC))
    doc["groups"][0]["parent"]["$ref"] = "#/texts/3"
    parent["prov"] *= 2
    with pytest.raises(ValueError, match="ambiguous inline location"):
        list(layout_rows(doc, SRC))
