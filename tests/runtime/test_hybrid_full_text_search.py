"""The full-text arm of ``search_documents``: how it merges with the dense arm and how it fails.

The SQL of the text arm runs against a real Postgres in
``tests/tools/index/test_index_runs_live_sql.py``.
"""

import logging
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.tools import ToolException
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy, _get_embedding_collection_store
from sqlalchemy.dialects import postgresql

from elitea_sdk.runtime.tools.vectorstore import VectorStoreWrapper
from elitea_sdk.runtime.tools.vectorstore_base import VectorStoreWrapperBase
from elitea_sdk.tools.vector_adapters import VectorStoreAdapter as adapter_module
from elitea_sdk.tools.vector_adapters.VectorStoreAdapter import ChromaAdapter, PGVectorAdapter

SKIPPED = "Full-text search skipped, dense results only"
FULL_TEXT = {"enabled": True, "weight": 0.3, "fields": ["page_content"], "language": "english"}


def doc(row_id, text, **metadata):
    return Document(id=row_id, page_content=text, metadata=metadata)


class FakeEmbeddings:
    def __init__(self):
        self.queries = []

    def embed_query(self, query):
        self.queries.append(query)
        return [0.0, 1.0]


class FakeStore:
    def __init__(self, dense):
        self.dense = dense  # (document, distance), nearest first
        self.embeddings = FakeEmbeddings()
        self.dense_filters = []

    def similarity_search_with_score(self, query, filter=None, k=4):
        self.dense_filters.append(filter)
        return self.dense[:k]


class FakeAdapter:
    def __init__(self, rows_by_field=None, error=None):
        self.rows_by_field = rows_by_field or {}
        self.error = error
        self.calls = []

    def is_vectorstore_type(self, vectorstore):
        return True

    def get_pending_run_ids(self, vectorstore_wrapper, index_name):
        return []

    def full_text_search(self, vectorstore_wrapper, query, embedding, field, language, filter, k):
        self.calls.append({"field": field, "language": language, "filter": filter, "k": k})
        if self.error:
            raise self.error
        return self.rows_by_field.get(field, [])


def dense_rows():
    return [
        (doc("row-a", "alpha", id="doc-a"), 0.2),  # score 0.8
        (doc("row-b", "beta", id="doc-b"), 0.4),  # score 0.6
    ]


def wrapper_for(adapter, dense=None):
    store = FakeStore(dense_rows() if dense is None else dense)
    return VectorStoreWrapperBase(llm=None, vectorstore_type="PGVector", vectorstore=store, vector_adapter=adapter)


def search(wrapper, full_text_search=FULL_TEXT, **kwargs):
    kwargs.setdefault("cut_off", 0.2)
    return wrapper.search_documents("ZX-4417-QK", doctype="document", full_text_search=full_text_search, **kwargs)


def scores(results):
    return [(item["page_content"], round(item["score"], 4)) for item in results]


class TestMerge:
    def test_a_text_only_hit_reaches_the_result_above_the_cut_off(self):
        # dense score 0.1 alone is under the cut_off of 0.2
        adapter = FakeAdapter({"page_content": [(doc("row-z", "zeta", id="doc-z"), 0.05, 0.9)]})

        results = search(wrapper_for(adapter))

        assert scores(results) == [("alpha", 0.8), ("beta", 0.6), ("zeta", 0.4)]
        assert results[2]["metadata"] == {"id": "doc-z"}

    def test_one_row_found_by_both_arms_is_one_entry(self):
        adapter = FakeAdapter({"page_content": [(doc("row-a", "alpha", id="doc-a"), 0.05, 0.2)]})

        results = search(wrapper_for(adapter))

        assert scores(results) == [("alpha", 1.1), ("beta", 0.6)]

    def test_the_list_is_sorted_again_before_search_top_cuts_it(self):
        adapter = FakeAdapter({"page_content": [(doc("row-b", "beta", id="doc-b"), 0.05, 0.4)]})

        results = search(wrapper_for(adapter), search_top=1)

        assert scores(results) == [("beta", 0.9)]

    def test_the_text_rank_is_relative_to_the_best_row_of_the_field(self):
        adapter = FakeAdapter({"page_content": [
            (doc("row-a", "alpha", id="doc-a"), 0.08, 0.2),
            (doc("row-b", "beta", id="doc-b"), 0.02, 0.4),
        ]})

        assert scores(search(wrapper_for(adapter))) == [("alpha", 1.1), ("beta", 0.675)]

    def test_each_field_adds_its_bonus_and_a_repeated_field_counts_once(self):
        row = (doc("row-z", "zeta", id="doc-z"), 0.05, 0.9)
        adapter = FakeAdapter({"page_content": [row], "title": [row]})

        results = search(wrapper_for(adapter), {**FULL_TEXT, "fields": ["page_content", "title", "page_content"]})

        assert ("zeta", 0.7) in scores(results)
        assert [call["field"] for call in adapter.calls] == ["page_content", "title"]

    def test_a_zero_text_rank_adds_no_bonus(self):
        adapter = FakeAdapter({"page_content": [(doc("row-a", "alpha", id="doc-a"), 0.0, 0.2)]})

        assert scores(search(wrapper_for(adapter))) == [("alpha", 0.8), ("beta", 0.6)]

    def test_chunks_of_one_document_stay_separate_entries(self):
        dense = [(doc("row-a", "first chunk", id="doc-a", chunk_id=1), 0.2)]
        adapter = FakeAdapter({"page_content": [
            (doc("row-b", "second chunk", id="doc-a", chunk_id=2), 0.05, 0.9),
        ]})

        results = search(wrapper_for(adapter, dense))

        assert scores(results) == [("first chunk", 0.8), ("second chunk", 0.4)]

    def test_a_text_hit_never_replaces_another_row_with_the_same_chunk_key(self):
        # title and body rows of one chunk share id and chunk_id
        dense = [(doc("row-body", "body", id="doc-a", chunk_id=1), 0.2)]
        adapter = FakeAdapter({"page_content": [
            (doc("row-title", "title", id="doc-a", chunk_id=1), 0.05, 0.0),
            (doc("row-body", "body", id="doc-a", chunk_id=1), 0.05, 0.2),
        ]})

        results = search(wrapper_for(adapter, dense))

        assert scores(results) == [("title", 1.3), ("body", 1.1)]

    def test_rows_without_a_document_id_get_their_own_entries(self):
        adapter = FakeAdapter({"page_content": [
            (doc("row-y", "yankee"), 0.05, 0.5),
            (doc("row-z", "zulu"), 0.05, 0.6),
        ]})

        results = search(wrapper_for(adapter, dense=[]))

        assert scores(results) == [("yankee", 0.8), ("zulu", 0.7)]

    def test_no_text_hit_leaves_the_dense_result(self, caplog):
        adapter = FakeAdapter()

        assert scores(search(wrapper_for(adapter))) == [("alpha", 0.8), ("beta", 0.6)]
        assert len(adapter.calls) == 1
        assert SKIPPED not in caplog.text

    def test_the_text_arm_gets_the_filter_of_the_dense_call(self):
        adapter = FakeAdapter()
        wrapper = wrapper_for(adapter)
        caller_filter = {"name": {"$nin": ["secret.txt"]}}

        search(wrapper, filter=caller_filter)

        assert adapter.calls[0]["filter"] == caller_filter == wrapper.vectorstore.dense_filters[0]

    def test_extended_search_gives_the_text_arm_the_document_chunk_filter(self):
        adapter = FakeAdapter()
        wrapper = wrapper_for(adapter)

        search(wrapper, filter={"collection": {"$eq": "idx"}}, extended_search=["title"])

        assert adapter.calls[0]["filter"] == wrapper.vectorstore.dense_filters[0]
        assert {"chunk_type": {"$eq": "document"}} in adapter.calls[0]["filter"]["$and"]

    @pytest.mark.parametrize("search_top, pool", [(1, 3), (10, 30), (50, 30)])
    def test_the_text_pool_is_as_large_as_the_dense_pool(self, search_top, pool):
        adapter = FakeAdapter()

        search(wrapper_for(adapter), search_top=search_top)

        assert adapter.calls[0]["k"] == pool

    def test_the_legacy_wrapper_merges_the_same_way(self):
        adapter = FakeAdapter({"page_content": [(doc("row-z", "zeta", id="doc-z"), 0.05, 0.9)]})
        wrapper = VectorStoreWrapper.model_construct(
            llm=None, vectorstore_type="PGVector", vectorstore=FakeStore(dense_rows()), vector_adapter=adapter)

        results = search(wrapper)

        assert scores(results) == [("alpha", 0.8), ("beta", 0.6), ("zeta", 0.4)]


class TestArmOff:
    @pytest.mark.parametrize("config", [
        None,
        {},
        {"fields": ["page_content"]},
        {"enabled": False, "fields": "not a list", "weight": "heavy"},
        {**FULL_TEXT, "weight": 0},
        {**FULL_TEXT, "weight": -1},
    ])
    def test_the_result_is_the_dense_result_and_nothing_extra_runs(self, config):
        adapter = FakeAdapter({"page_content": [(doc("row-z", "zeta", id="doc-z"), 0.05, 0.9)]})
        wrapper = wrapper_for(adapter)

        results = search(wrapper, config)

        assert results == [
            {"page_content": "alpha", "metadata": {"id": "doc-a"}, "score": 1 - 0.2},
            {"page_content": "beta", "metadata": {"id": "doc-b"}, "score": 1 - 0.4},
        ]
        assert adapter.calls == []
        assert wrapper.vectorstore.embeddings.queries == []


class TestBadShape:
    @pytest.mark.parametrize("config", [
        {"enabled": True},
        {"enabled": True, "fields": []},
        {"enabled": True, "fields": "page_content"},
        {"enabled": True, "fields": [""]},
        {"enabled": True, "fields": ["page_content", 7]},
        {**FULL_TEXT, "weight": "0.3"},
        {**FULL_TEXT, "weight": None},
        {**FULL_TEXT, "weight": True},
        {**FULL_TEXT, "weight": float("nan")},
        {**FULL_TEXT, "weight": float("inf")},
        ["page_content"],
    ])
    def test_it_is_a_tool_error_before_any_query(self, config):
        adapter = FakeAdapter()
        wrapper = wrapper_for(adapter)

        with pytest.raises(ToolException, match="full_text_search"):
            search(wrapper, config)

        assert wrapper.vectorstore.dense_filters == []
        assert adapter.calls == []


class TestLanguage:
    @pytest.mark.parametrize("given, used", [("English", "english"), (None, "english"), ("", "english")])
    def test_the_name_is_lowercased_and_defaults_to_english(self, given, used):
        adapter = FakeAdapter()

        search(wrapper_for(adapter), {**FULL_TEXT, "language": given})

        assert adapter.calls[0]["language"] == used

    @pytest.mark.parametrize("language", [
        "english; drop table x", "english\n", "pg_catalog.english", "a" * 64, "польська", "english\x00", ["english"], 7,
    ])
    def test_a_name_that_is_not_a_config_name_gives_dense_results_and_a_warning(self, language, caplog):
        adapter = FakeAdapter()

        with caplog.at_level(logging.WARNING):
            results = search(wrapper_for(adapter), {**FULL_TEXT, "language": language})

        assert scores(results) == [("alpha", 0.8), ("beta", 0.6)]
        assert adapter.calls == []
        assert [r.getMessage() for r in caplog.records] == [f"{SKIPPED}: invalid language name"]


@pytest.fixture
def database(monkeypatch):
    """Stands in for the Postgres session of the adapter and keeps what it is asked to run."""
    asked = SimpleNamespace(statements=[], rows=[])

    class RecordingSession:
        def __init__(self, bind):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def execute(self, statement):
            asked.statements.append(statement)
            return SimpleNamespace(all=lambda: asked.rows)

    monkeypatch.setattr(adapter_module, "Session", RecordingSession)
    return asked


def library_store(collection):
    """A langchain_postgres store with its real tables and filter builder, and no connection."""
    store = PGVector.__new__(PGVector)
    store.EmbeddingStore, store.CollectionStore = _get_embedding_collection_store()
    store._distance_strategy = DistanceStrategy.COSINE
    store.session_maker = SimpleNamespace(bind=None)
    store.get_collection = lambda session: collection
    return store


def adapter_search(field="page_content", filter=None, collection=SimpleNamespace(uuid="collection-uuid"), k=7):
    wrapper = SimpleNamespace(vectorstore=library_store(collection))
    return PGVectorAdapter().full_text_search(wrapper, "bay four", [0.0, 1.0], field, "english", filter, k)


def compiled(statement):
    result = statement.compile(dialect=postgresql.dialect())
    return " ".join(str(result).split()), list(result.params.values())


class TestAdapterStatement:
    def test_it_reads_one_collection_with_the_filter_under_a_timeout(self, database):
        adapter_search(filter={"name": {"$nin": ["secret.txt"]}})

        assert str(database.statements[0]) == "SET LOCAL statement_timeout = 5000"
        sql, values = compiled(database.statements[1])
        assert "langchain_pg_embedding.collection_id = " in sql
        assert "to_tsvector(CAST(%(param_1)s AS REGCONFIG), langchain_pg_embedding.document) @@ " in sql
        assert "ORDER BY ts_rank(" in sql and " LIMIT " in sql
        assert "embedding <=> " in sql
        assert "cmetadata ->> " in sql and "NOT IN" in sql
        assert {"collection-uuid", "english", "bay four", "name", 7} <= {v for v in values if isinstance(v, (str, int))}
        assert ["secret.txt"] in values
        assert "secret.txt" not in sql

    def test_a_metadata_field_name_is_a_bound_value_never_sql(self, database):
        adapter_search(field="x' OR '1'='1")

        sql, values = compiled(database.statements[1])
        assert "x' OR" not in sql
        assert "x' OR '1'='1" in values
        assert "langchain_pg_embedding.cmetadata ->> " in sql
        assert "langchain_pg_embedding.document)" not in sql

    def test_without_a_filter_only_the_collection_and_the_text_restrict_the_rows(self, database):
        adapter_search()

        sql, _ = compiled(database.statements[1])
        assert "cmetadata ->" not in sql

    def test_a_missing_collection_runs_no_query(self, database):
        assert adapter_search(collection=None) == []
        assert database.statements == []

    def test_a_row_becomes_a_document_with_its_row_id_rank_and_distance(self, database):
        database.rows = [SimpleNamespace(id=7, document=None, cmetadata=None, rank=1, distance=0.25)]

        assert adapter_search() == [(Document(id="7", page_content="", metadata={}), 1.0, 0.25)]


class TestFailure:
    def test_a_text_arm_error_gives_dense_results_and_one_warning_without_the_error_text(self, caplog):
        adapter = FakeAdapter(error=RuntimeError("connection to db-host with password=hunter2 failed"))

        with caplog.at_level(logging.WARNING):
            results = search(wrapper_for(adapter), {**FULL_TEXT, "fields": ["page_content", "title"]})

        assert scores(results) == [("alpha", 0.8), ("beta", 0.6)]
        assert [(r.levelname, r.getMessage()) for r in caplog.records] == [("WARNING", f"{SKIPPED}: RuntimeError")]

    def test_a_failure_of_a_later_field_drops_the_bonuses_of_the_earlier_one(self, caplog):
        class FailsOnTitle(FakeAdapter):
            def full_text_search(self, vectorstore_wrapper, query, embedding, field, language, filter, k):
                if field == "title":
                    raise TimeoutError()
                return [(doc("row-b", "beta", id="doc-b"), 0.05, 0.4)]

        with caplog.at_level(logging.WARNING):
            results = search(wrapper_for(FailsOnTitle()), {**FULL_TEXT, "fields": ["page_content", "title"]})

        assert scores(results) == [("alpha", 0.8), ("beta", 0.6)]
        assert f"{SKIPPED}: TimeoutError" in caplog.text

    def test_an_embedding_error_gives_dense_results_and_a_warning(self, caplog):
        wrapper = wrapper_for(FakeAdapter())

        def fail(query):
            raise ConnectionError()

        wrapper.vectorstore.embeddings.embed_query = fail

        with caplog.at_level(logging.WARNING):
            results = search(wrapper)

        assert scores(results) == [("alpha", 0.8), ("beta", 0.6)]
        assert f"{SKIPPED}: ConnectionError" in caplog.text

    def test_a_chroma_store_gives_dense_results_and_a_warning(self, caplog):
        wrapper = wrapper_for(ChromaAdapter())

        with caplog.at_level(logging.WARNING):
            results = search(wrapper)

        assert scores(results) == [("alpha", 0.8), ("beta", 0.6)]
        assert f"{SKIPPED}: not supported" in caplog.text
        assert wrapper.vectorstore.embeddings.queries == []
