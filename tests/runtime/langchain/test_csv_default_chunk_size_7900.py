# Copyright (c) 2026 EPAM Systems
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CSV indexing chunks at LOADER_MAX_TOKENS_DEFAULT unless the user overrides it (#7900)."""

import csv
import io

import pytest
import tiktoken

from elitea_sdk.runtime.langchain.constants import LOADER_MAX_TOKENS_DEFAULT
from elitea_sdk.runtime.langchain.document_loaders.constants import loaders_allowed_to_override
from elitea_sdk.tools.utils import content_parser

ROW_COUNT = 5_000
LARGE_CSV = ("id,name,city\n" + "".join(f"{i},Alice {i},Paris\n" for i in range(ROW_COUNT))).encode()


def tokens_of(text):
    return len(tiktoken.get_encoding("cl100k_base").encode(text))


def row_tokens_of(text):
    """The loader budgets max_tokens over its rows, without the joining newlines."""
    return sum(tokens_of(row) for row in text.splitlines())


def row_tokens(chunk):
    return row_tokens_of(chunk.page_content)


def index_csv(chunking_config):
    return list(content_parser.process_content_by_type(LARGE_CSV, "big.csv", chunking_config=chunking_config))


def test_the_indexing_form_default_is_a_bounded_chunk_size():
    assert loaders_allowed_to_override[".csv"]["max_tokens"] == LOADER_MAX_TOKENS_DEFAULT


@pytest.mark.parametrize(
    "chunking_config",
    [None, {}, {".csv": {}}, {".csv": {"max_tokens": LOADER_MAX_TOKENS_DEFAULT}}, {".csv": dict(loaders_allowed_to_override[".csv"])}],
    ids=["no-config", "empty-config", "empty-extension", "form-max-tokens", "whole-form-default"],
)
def test_indexing_a_large_csv_with_the_default_config_splits_it(chunking_config):
    chunks = index_csv(chunking_config)

    assert len(chunks) > 1
    assert max(row_tokens(chunk) for chunk in chunks) <= LOADER_MAX_TOKENS_DEFAULT
    assert "\n".join(chunk.page_content for chunk in chunks) == LARGE_CSV.decode().rstrip("\n")


@pytest.mark.parametrize("max_tokens", [64, 1000])
def test_indexing_keeps_the_chunk_size_the_user_chose(max_tokens):
    chunks = index_csv({".csv": {"max_tokens": max_tokens}})

    assert max(row_tokens(chunk) for chunk in chunks) <= max_tokens


def test_indexing_keeps_the_whole_file_as_one_chunk_when_the_user_asks_for_it():
    chunks = index_csv({".csv": {"max_tokens": -1}})

    assert [chunk.page_content for chunk in chunks] == [LARGE_CSV.decode().rstrip("\n")]


MULTILINE_RECORDS = [f'{i},"note {i} line one\nline two with ""quotes""\nline three",done' for i in range(400)]
MULTILINE_CSV = ("id,note,status\n" + "\n".join(MULTILINE_RECORDS) + "\n").encode()


@pytest.mark.parametrize("max_tokens", [LOADER_MAX_TOKENS_DEFAULT, 64])
def test_a_quoted_field_spanning_lines_stays_inside_one_chunk(max_tokens):
    chunks = list(content_parser.process_content_by_type(MULTILINE_CSV, "notes.csv", chunking_config={".csv": {"max_tokens": max_tokens}}))

    assert len(chunks) > 1
    chunk_records = [record for chunk in chunks for record in list(csv.reader(io.StringIO(chunk.page_content)))]
    assert chunk_records == list(csv.reader(io.StringIO(MULTILINE_CSV.decode())))


def test_one_chunk_per_file_is_the_file_text_for_multi_line_records():
    chunks = list(content_parser.process_content_by_type(MULTILINE_CSV, "notes.csv", chunking_config={".csv": {"max_tokens": -1}}))

    assert [chunk.page_content for chunk in chunks] == [MULTILINE_CSV.decode().rstrip("\n")]


STRAY_QUOTE_CSV = (
    "id,product,price\n"
    + "".join(f'{i},Monitor 27",199.99\n' if i in (2, 3000) else f"{i},Desk lamp {i},19.99\n" for i in range(5000))
).encode()


def test_a_stray_quote_in_an_unquoted_field_does_not_merge_the_rest_of_the_file():
    chunks = list(content_parser.process_content_by_type(STRAY_QUOTE_CSV, "products.csv"))

    assert max(row_tokens(chunk) for chunk in chunks) <= LOADER_MAX_TOKENS_DEFAULT
    assert "\n".join(chunk.page_content for chunk in chunks) == STRAY_QUOTE_CSV.decode().rstrip("\n")


@pytest.mark.parametrize(
    "opening_row, closing_row",
    [('1,"5 inch', None), ('501,"unterminated starts here', None), ('1,"5 inch', '3000,Monitor 27",199.99')],
    ids=["unclosed-at-top", "unclosed-mid-file", "closed-thousands-of-rows-later"],
)
def test_an_opening_quote_left_open_does_not_merge_the_following_rows(opening_row, closing_row):
    rows = [f"{i},Desk lamp {i},19.99" for i in range(5000)]
    rows[1] = opening_row
    if closing_row:
        rows[3000] = closing_row
    text = "id,product,price\n" + "\n".join(rows) + "\n"

    chunks = list(content_parser.process_content_by_type(text.encode(), "products.csv"))

    assert max(row_tokens(chunk) for chunk in chunks) <= LOADER_MAX_TOKENS_DEFAULT
    assert "\n".join(chunk.page_content for chunk in chunks) == text.rstrip("\n")


def test_the_repeated_header_is_the_first_line_even_when_it_opens_a_quote():
    rows = [f"{i},Desk lamp {i},19.99" for i in range(3000)]
    rows[2000] = '2000,Monitor 27",199.99'
    text = '"id,product,price\n' + "\n".join(rows) + "\n"

    chunks = list(content_parser.process_content_by_type(
        text.encode(), "products.csv", chunking_config={".csv": {"add_header_to_chunks": True}}))

    assert {chunk.page_content.split("\n", 1)[0] for chunk in chunks} == {'"id,product,price'}
    assert max(row_tokens(chunk) for chunk in chunks) <= LOADER_MAX_TOKENS_DEFAULT + tokens_of('"id,product,price')


def test_a_long_multi_line_field_gets_chunks_of_its_own():
    note_lines = [f"paragraph {p}: " + "lorem ipsum dolor sit amet " * 8 for p in range(20)]
    before = [f"{i},short,done" for i in range(30)]
    after = [f"{i},short,done" for i in range(200, 230)]
    note_record = '100,"' + "\n".join(note_lines) + '",done'
    text = "id,note,status\n" + "\n".join(before + [note_record] + after) + "\n"

    chunks = [chunk.page_content for chunk in content_parser.process_content_by_type(text.encode(), "notes.csv")]

    note_chunks = [chunk for chunk in chunks if "paragraph" in chunk]
    assert "\n".join(note_chunks) == note_record
    assert all(row_tokens_of(chunk) <= LOADER_MAX_TOKENS_DEFAULT for chunk in note_chunks)
    other_records = [record for chunk in chunks if chunk not in note_chunks for record in csv.reader(io.StringIO(chunk))]
    assert other_records == list(csv.reader(io.StringIO("\n".join(["id,note,status"] + before + after))))


@pytest.mark.parametrize("text", ['a,"b\n\n', 'a,b\n1,"x\ny"\n2,Monitor 27",3\n\n', 'id\n"unclosed\nrest\n'])
def test_one_chunk_per_file_keeps_the_text_the_loader_produced_before(text):
    chunks = list(content_parser.process_content_by_type(text.encode(), "edge.csv", chunking_config={".csv": {"max_tokens": -1}}))

    assert [chunk.page_content for chunk in chunks] == ["\n".join(text.splitlines()).rstrip("\n")]


def test_a_field_beyond_the_csv_module_size_limit_still_indexes_every_line():
    text = "id,blob\n" + "".join(f"{i},row {i}\n" for i in range(200)) + "201," + "x" * (csv.field_size_limit() + 1) + "\n202,end\n"

    chunks = list(content_parser.process_content_by_type(text.encode(), "blob.csv"))

    assert "\n".join(chunk.page_content for chunk in chunks) == text.rstrip("\n")


def test_a_row_holding_a_special_token_is_indexed_as_text():
    text = "id,text\n1,hello <|endoftext|> world\n2,x\n"

    chunks = list(content_parser.process_content_by_type(text.encode(), "prompts.csv"))

    assert [chunk.page_content for chunk in chunks] == [text.rstrip("\n")]


def test_read_file_still_returns_the_whole_file():
    content = content_parser.parse_file_content(file_name="big.csv", file_content=LARGE_CSV)

    assert LARGE_CSV.decode().rstrip("\n") in str(content)
