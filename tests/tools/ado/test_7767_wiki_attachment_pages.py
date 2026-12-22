"""#7767: ADO lists /.attachments/*.md files as wiki pages, so linked ones were indexed twice."""
from types import SimpleNamespace

import pytest

from elitea_sdk.tools.ado.wiki.ado_wrapper import AzureDevOpsApiWrapper
from elitea_sdk.tools.base_indexer_toolkit import IndexingStats, IndexingStatus

LINKED = "/.attachments/x-1a.md"
UNLINKED = "/.attachments/y-2b.md"


def _load(pages, **params):
    """Documents the run stores: the loaded pages, then the attachments each page emits."""
    wiki = AzureDevOpsApiWrapper.model_construct(organization_url="https://dev.azure.com/x", project="p")
    stats = IndexingStats()
    wiki._indexing_stats = stats
    wiki._resolve_wiki_identifier = lambda _wid: "wiki-id"
    paths = list(pages)
    wiki._iter_wiki_pages = lambda _wid: iter([SimpleNamespace(id=i, path=p) for i, p in enumerate(paths)])
    wiki._client = SimpleNamespace(get_page_by_id=lambda id, **_: SimpleNamespace(
        page=SimpleNamespace(content=pages[paths[id]])))
    wiki._get_repos_wrapper = lambda _wid: object()
    wiki._attachment_repo_path = lambda url, _wid: url
    wiki._download_attachment_with_retry = lambda _repos, _path: b"attachment text"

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
