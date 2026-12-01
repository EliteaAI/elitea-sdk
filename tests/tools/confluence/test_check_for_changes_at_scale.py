"""`check_for_changes` on a Confluence space of 2000 pages.

The client is faked: no network. The bound shows that the call count and the in-memory work scale,
not that a real space of this size lists fast.
Lives outside tests/tools/index/ because CI skips that directory.
"""
import json
import threading
import time

import pytest

from elitea_sdk.runtime.tools.vectorstore_base import VectorStoreWrapperBase
from elitea_sdk.tools.confluence.api_wrapper import ConfluenceAPIWrapper

PAGE_COUNT = 2000
TIME_BOUND_SECONDS = 10.0
WHEN = "2024-03-05T10:00:00.000Z"


class LargeSpace:
    url = "https://example.test/wiki"

    def __init__(self):
        self.listing_calls = 0
        self.attachment_calls = []

    def get_all_pages_from_space(self, space, start=0, limit=50, status=None, expand=None):
        self.listing_calls += 1
        no_one = {"results": []}
        return [{"id": str(number), "title": f"Page {number}", "status": "current", "version": {"when": WHEN},
                 "restrictions": {"read": {"restrictions": {"user": no_one, "group": no_one}}}}
                for number in range(start, min(start + limit, PAGE_COUNT))]

    def get_attachments_from_content(self, page_id):
        self.attachment_calls.append((page_id, threading.get_ident()))
        return {"results": []}


@pytest.mark.parametrize("include_attachments", [False, True], ids=["pages", "pages-with-attachments"])
def test_two_thousand_pages_check_within_time_bound(monkeypatch, include_attachments):
    space = LargeSpace()
    config = {"space_key": "S", "max_pages": 5000, "include_attachments": include_attachments}
    rows = {str(number): {"metadata": {"id": str(number), "title": f"Page {number}", "updated_on": WHEN}}
            for number in range(PAGE_COUNT)}
    meta = {"metadata": {"index_configuration": json.dumps(config), "unindexed_items": "{}"}}
    monkeypatch.setattr(VectorStoreWrapperBase, "_ensure_vectorstore_initialized", lambda self: None)
    monkeypatch.setattr(VectorStoreWrapperBase, "get_index_meta", lambda self, name: meta)
    monkeypatch.setattr(ConfluenceAPIWrapper, "_get_indexed_data", lambda self, name: rows)
    wrapper = ConfluenceAPIWrapper.model_construct(client=space, base_url=space.url, llm=None)

    started = time.perf_counter()
    report = wrapper.check_for_changes("idx")
    seconds = time.perf_counter() - started

    assert report["status"] == "up_to_date" and report["counts"]["unchanged"] == PAGE_COUNT
    assert space.listing_calls <= 21
    assert len(space.attachment_calls) == (PAGE_COUNT if include_attachments else 0)
    assert len({thread for _, thread in space.attachment_calls}) <= 4
    assert seconds < TIME_BOUND_SECONDS
