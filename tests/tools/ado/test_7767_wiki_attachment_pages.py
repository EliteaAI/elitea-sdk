"""#7767: ADO lists /.attachments/*.md files as wiki pages, so linked ones were indexed twice."""
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from elitea_sdk.runtime.tools.vectorstore_base import VectorStoreWrapperBase
from elitea_sdk.runtime.utils.utils import IndexerKeywords
from elitea_sdk.tools import base_indexer_toolkit
from elitea_sdk.tools.ado.wiki.ado_wrapper import AzureDevOpsApiWrapper
from elitea_sdk.tools.base_indexer_toolkit import IndexingStats, IndexingStatus
from elitea_sdk.tools.chunkers import __all__ as chunkers
from tests.tools.test_clean_index_after_change_check import FakeVectorStore, StagedAdapter, split_by_line

LINKED = "/.attachments/x-1a.md"
UNLINKED = "/.attachments/y-2b.md"


def _wiki(pages, repo=True):
    wiki = AzureDevOpsApiWrapper.model_construct(organization_url="https://dev.azure.com/x", project="p")
    stats = IndexingStats()
    wiki._indexing_stats = stats
    wiki._resolve_wiki_identifier = lambda _wid: "wiki-id"
    paths = list(pages)
    wiki._iter_wiki_pages = lambda _wid: iter([SimpleNamespace(id=i, path=p) for i, p in enumerate(paths)])
    wiki._client = SimpleNamespace(get_page_by_id=lambda id, **_: SimpleNamespace(
        page=SimpleNamespace(content=pages[paths[id]])))
    wiki._get_repos_wrapper = lambda _wid: object() if repo else None
    wiki._attachment_repo_path = lambda url, _wid: url
    wiki._download_attachment_with_retry = lambda _repos, _path: b"attachment text"
    return wiki, stats


def _load(pages, repo=True, **params):
    """Documents the run stores: the loaded pages, then the attachments each page emits."""
    wiki, stats = _wiki(pages, repo)
    loaded = list(wiki._base_loader(**params))
    dependents = [dep for doc in loaded for dep in wiki._process_document(doc)]
    return [d.metadata["path"] for d in loaded], [d.metadata["id"] for d in dependents], stats


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("listed_as", [LINKED, "/.attachments/x 1a.md"])
@pytest.mark.parametrize("attachment_first", [True, False])
def test_linked_attachment_is_indexed_once_with_its_page(workers, listed_as, attachment_first):
    pages = [("/Home", f"See [x]({LINKED})"), (listed_as, "attachment text")]
    paths, dependents, stats = _load(
        dict(reversed(pages) if attachment_first else pages), include_attachments=True, workers=workers)

    assert paths == ["/Home"]
    assert len(dependents) == 1 and dependents[0].endswith("::.attachments/x-1a.md")
    assert stats.documents_skipped_attachment == {listed_as}
    assert stats.total_fetched == 2 and stats.total_skipped == 1


def test_unlinked_attachment_page_is_still_indexed():
    paths, dependents, stats = _load({UNLINKED: "text", "/Home": "no links"}, include_attachments=True)

    assert paths == ["/Home", UNLINKED]
    assert dependents == []
    assert stats.total_fetched == 2 and stats.total_skipped == 0


def test_attachment_pages_stay_pages_without_include_attachments():
    paths, dependents, stats = _load({"/Home": f"[x]({LINKED})", LINKED: "text"})

    assert paths == ["/Home", LINKED]
    assert dependents == []
    assert stats.total_skipped == 0


def test_path_filter_still_applies_to_unlinked_attachment_pages():
    paths, _, stats = _load({"/Home": "no links", UNLINKED: "text"}, include_attachments=True, path_contains="home")

    assert paths == ["/Home"]
    assert stats.documents_skipped_filtered == {UNLINKED}


def test_report_names_the_reason():
    _, _, stats = _load({"/Home": f"[x]({LINKED})", LINKED: "text"}, include_attachments=True)
    report = stats.build_report(IndexingStatus.OK, 1, ("page", "pages"), ("attachment", "attachments"))

    groups = [g for c in report["categories"] for g in c["groups"]]
    assert [(g["reason"], g["count"]) for g in groups] == [("attachment", 1)]
    assert report["totals"]["skipped"] == 1 and report["totals"]["total"] == 2


def test_a_linked_attachment_stays_a_page_when_the_repo_cannot_be_reached():
    paths, dependents, stats = _load(
        {"/Home": f"[x]({LINKED})", LINKED: "text"}, repo=False, include_attachments=True)

    assert paths == ["/Home", LINKED]
    assert dependents == []
    assert stats.documents_skipped_attachment == set()


class _Adapter(StagedAdapter):
    """Tells an attachment row from a page row, as the pgvector adapter does."""

    def get_indexed_data(self, wrapper, index_name):
        found = super().get_indexed_data(wrapper, index_name)
        for key, entry in found.items():
            parent = entry["metadata"].get(IndexerKeywords.PARENT.value)
            if parent is not None:
                entry[IndexerKeywords.PARENT.value] = parent
                found[str(parent)][IndexerKeywords.DEPENDENT_DOCS.value].append(key)
        return found


@pytest.fixture
def index(monkeypatch):
    """Runs index_data on an in-memory index; returns the ids of the stored rows, one per chunk."""
    wiki, _ = _wiki({"/Home": f"See [x]({LINKED})", LINKED: "attachment text"})
    store = FakeVectorStore()
    for name, value in (("vectorstore", store), ("vector_adapter", _Adapter()), ("toolkit_id", None),
                        ("max_docs_per_add", 100), ("embeddings", None), ("llm", None)):
        object.__setattr__(wiki, name, value)
    monkeypatch.setitem(chunkers, "by_line", split_by_line)
    monkeypatch.setattr(VectorStoreWrapperBase, "_ensure_vectorstore_initialized", lambda self: None)
    monkeypatch.setattr(VectorStoreWrapperBase, "get_indexed_count", lambda self, name: len(self.vectorstore.data_rows()))
    monkeypatch.setattr(base_indexer_toolkit, "process_document_by_type", lambda document, content, **_: iter(
        [Document(page_content=content.decode(), metadata={**document.metadata, "chunk_id": 1})]))
    for name in ("_is_scheduled_run", "_log_tool_event", "_emit_index_event"):
        monkeypatch.setattr(AzureDevOpsApiWrapper, name, lambda self, *a, **kw: None)

    def run(**params):
        result = wiki.index_data(index_name="docs", **params)
        return sorted(str(row["metadata"]["id"]) for row in store.data_rows()), result

    run.wiki = wiki
    return run


@pytest.mark.parametrize("clean_index", [True, False])
def test_the_old_page_row_goes_once_the_attachment_is_indexed_with_its_page(index, clean_index):
    assert index()[0] == ["0", "1"]

    rows, result = index(include_attachments=True, clean_index=clean_index)

    assert rows == ["0", "0::.attachments/x-1a.md"]
    assert "Kept" not in str(result)


@pytest.mark.parametrize("clean_index", [True, False])
def test_an_index_that_holds_both_copies_keeps_only_the_attachment(index, clean_index):
    index(include_attachments=True)
    index.wiki.vectorstore.add_texts(["attachment text"], metadatas=[{
        "id": "1", "path": LINKED, "wiki": "wiki-id", "collection": "docs", "chunk_id": 1, "updated_on": "old"}])

    assert index(include_attachments=True, clean_index=clean_index)[0] == ["0", "0::.attachments/x-1a.md"]


@pytest.mark.parametrize("failure", ["download", "empty"])
def test_the_old_page_row_stays_when_the_attachment_cannot_be_indexed(index, failure):
    def download(_repos, _path):
        if failure == "download":
            raise RuntimeError("403")
        return b""

    index()
    index.wiki._download_attachment_with_retry = download

    assert index(include_attachments=True, clean_index=True)[0] == ["0", "1"]


def test_a_second_run_changes_nothing(index):
    index(include_attachments=True)
    assert index(include_attachments=True)[0] == ["0", "0::.attachments/x-1a.md"]
