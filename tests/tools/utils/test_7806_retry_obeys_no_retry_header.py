import httpx
import openai
import pytest
from langchain_core.documents import Document
from tenacity import wait_none

from elitea_sdk.runtime.langchain.interfaces.llm_processor import add_documents
from elitea_sdk.tools.utils.retry import is_server_error_retriable

add_documents_without_backoff = add_documents.retry_with(wait=wait_none())

_UNREACHABLE_PROVIDER_BODY = {"error": {"message": "Could not connect to the model provider.", "code": "503"}}


def _gateway_response(status_code, headers=None):
    return httpx.Response(
        status_code,
        headers=headers,
        json=_UNREACHABLE_PROVIDER_BODY,
        request=httpx.Request("POST", "https://elitea.example.com/llm/v1/embeddings"),
    )


def _openai_error(status_code, headers=None):
    response = _gateway_response(status_code, headers)
    return openai.InternalServerError("Error code: %s" % status_code, response=response, body=response.json())


def _httpx_error(status_code, headers=None):
    response = _gateway_response(status_code, headers)
    return httpx.HTTPStatusError("Server error", request=response.request, response=response)


class EmbeddingFailingVectorStore:
    def __init__(self, exception):
        self.exception = exception
        self.attempts = 0

    def add_texts(self, texts, metadatas=None, ids=None):
        self.attempts += 1
        raise self.exception


def _flush_one_document(vectorstore):
    return add_documents_without_backoff(
        vectorstore=vectorstore,
        documents=[Document(page_content="chunk", metadata={"source": "a.py"})],
    )


@pytest.mark.parametrize("make_error", [_openai_error, _httpx_error])
class TestServerMarkedFinalResponse:
    def test_503_marked_final_is_not_retriable(self, make_error):
        assert is_server_error_retriable(make_error(503, {"x-should-retry": "false"})) is False

    def test_503_without_the_mark_stays_retriable(self, make_error):
        assert is_server_error_retriable(make_error(503)) is True

    def test_503_the_server_asks_to_retry_stays_retriable(self, make_error):
        assert is_server_error_retriable(make_error(503, {"x-should-retry": "true"})) is True


def test_indexing_stops_after_one_call_when_the_gateway_marks_the_provider_unreachable():
    vectorstore = EmbeddingFailingVectorStore(_openai_error(503, {"x-should-retry": "false"}))

    with pytest.raises(openai.InternalServerError):
        _flush_one_document(vectorstore)

    assert vectorstore.attempts == 1


def test_indexing_still_retries_a_provider_503():
    vectorstore = EmbeddingFailingVectorStore(_openai_error(503))

    with pytest.raises(openai.InternalServerError):
        _flush_one_document(vectorstore)

    assert vectorstore.attempts == 5
