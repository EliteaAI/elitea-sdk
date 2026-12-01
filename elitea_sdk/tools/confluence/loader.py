import re
from io import BytesIO
from typing import Iterator, Optional, List
from logging import getLogger

import requests
from langchain_core.documents import Document

logger = getLogger(__name__)
from PIL import Image
from langchain_community.document_loaders import ConfluenceLoader
from langchain_community.document_loaders.confluence import ContentFormat
from langchain_core.messages import HumanMessage
from pdf2image import convert_from_bytes
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
# from reportlab.graphics import renderPM
# from svglib.svglib import svg2rlg

from .utils import bytes_to_base64
from ...runtime.langchain.tools.utils import encode_image_for_llm

Image.MAX_IMAGE_PIXELS = 300_000_000

# What a listing reads about a page: its version and who may read it, never its body
LISTING_EXPAND = 'version,restrictions.read.restrictions.user,restrictions.read.restrictions.group'


def error_response(error: BaseException):
    """The HTTP response behind a client error, or None. Some atlassian errors keep it in `reason`."""
    for source in (error, getattr(error, 'reason', None)):
        response = getattr(source, 'response', None)
        if response is not None:  # a 4xx requests.Response is falsy, so it is not truth-tested
            return response
    return None


def _error_status(error: BaseException) -> Optional[int]:
    return getattr(error_response(error), 'status_code', None)


class EliteAConfluenceLoader(ConfluenceLoader):

    # Set when a listing gathered max_pages: the source may hold more pages than were read
    reached_page_cap = False

    def __init__(self, confluence_client, llm, bins_with_llm=False, **kwargs):
        self.bins_with_llm = bins_with_llm
        self.prompt = kwargs.get('prompt', """
## Image Type: Diagrams (e.g., Sequence Diagram, Context Diagram, Component Diagram)
**Prompt**: 
"Analyze the given diagram to identify and describe the connections and relationships between components. Provide a detailed flow of interactions, highlighting key elements and their roles within the system architecture. Provide result in functional specification format ready to be used by BA's, Developers and QA's."
## Image Type: Application Screenshots
**Prompt**: 
"Examine the application screenshot to construct a functional specification. Detail the user experience by identifying and describing all UX components, their functions, and the overall flow of the screen."
## Image Type: Free Form Screenshots (e.g., Text Documents, Excel Sheets)
**Prompt**: 
"Extract and interpret the text from the screenshot. Establish and describe the relationships between the text and any visible components, providing a comprehensive understanding of the content and context."
## Image Type: Mockup Screenshots
**Prompt**: 
"Delve into the UX specifics of the mockup screenshot. Offer a detailed description of each component, focusing on design elements, user interactions, and the overall user experience."
### Instructions:
- Ensure clarity and precision in the analysis for each image type.
- Avoid introducing information does not present in the image.
- Maintain a structured and logical flow in the output to enhance understanding and usability.
- Avoid presenting the entire prompt for user.
    """)
        self.llm = llm
        for key in ['bins_with_llm', 'prompt', 'llm']:
            try:
                del kwargs[key]
            except:
                pass
        # utilize adjusted URL from Confluence instance for base_url
        self.base_url = confluence_client.url
        self.space_key = kwargs.get('space_key')
        self.page_ids = kwargs.get('page_ids')
        self.label = kwargs.get('label')
        self.cql = kwargs.get('cql')
        self.include_restricted_content = kwargs.get('include_restricted_content', False)
        self.include_archived_content = kwargs.get('include_archived_content', False)
        self.include_attachments = kwargs.get('include_attachments', False)
        self.include_comments = kwargs.get('include_comments', False)
        self.include_labels = kwargs.get('include_labels', False)
        self.content_format: ContentFormat = kwargs.get('content_format', ContentFormat.VIEW)
        self.limit = kwargs.get('limit', 10)
        max_pages = kwargs.get('max_pages')  # a saved configuration can hold null
        self.max_pages = 1000 if max_pages is None else max_pages
        # The saved page ids that the index run skipped on a 404
        self.skipped_page_ids: List[str] = []
        # The count of unlisted pages that the index run keeps because it could not confirm that they left
        self.unconfirmed_pages = 0
        self.ocr_languages = kwargs.get('ocr_languages')
        self.keep_markdown_format = kwargs.get('keep_markdown_format', True)
        self.keep_newlines = kwargs.get('keep_newlines', True)
        self.number_of_retries: int = kwargs.get('number_of_retries', 3)
        self.min_retry_seconds: int = kwargs.get('min_retry_seconds', 5)
        self.max_retry_seconds: int = kwargs.get('max_retry_seconds', 60)
        if self.space_key and (self.label or self.cql or self.page_ids):
            # Space combined with other filters narrows them instead of adding the whole space
            self.cql = self._space_scoped_cql(self.space_key, self.cql, self.label, self.page_ids)
            self.label = None
            self.page_ids = None
            self.space_key = None
        self.confluence = confluence_client

    @staticmethod
    def _cql_quote(value) -> str:
        return '"' + str(value).replace('\\', '\\\\').replace('"', '\\"') + '"'

    @staticmethod
    def _split_order_by(cql: str) -> tuple:
        """`cql` as (condition, order by clause). The clause is empty when `cql` has none.

        The words "order by" inside a quoted value are part of the condition.
        """
        # A quoted value is matched as a whole, so the search never looks for the clause inside it
        parts = re.finditer(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(\s+order\s+by\s+.*$)''', cql,
                            flags=re.IGNORECASE | re.DOTALL)
        start = next((part.start() for part in parts if part.group(1)), len(cql))
        return cql[:start], cql[start:]

    @classmethod
    def _space_scoped_cql(cls, space_key: str, cql: Optional[str], label: Optional[str],
                          page_ids: Optional[List[str]]) -> str:
        """Fold CQL, label and page id filters into one CQL query limited to space_key.

        Upstream runs each filter as an independent query (a union); label and page id lookups cannot be
        limited to a space, so the union is expressed as one OR-ed CQL query intersected with the space.
        """
        cql, order_by = cls._split_order_by(cql or '')
        conditions = []
        if cql and cql.strip():
            conditions.append(f'({cql.strip()})')
        if label:
            conditions.append(f'(type=page AND label={cls._cql_quote(label)})')
        if page_ids:
            conditions.append(f'(id in ({",".join(cls._cql_quote(page_id) for page_id in page_ids)}))')
        return f'space={cls._cql_quote(space_key)} AND ({" OR ".join(conditions)}){order_by}'

    def paginate_request(self, retrieval_method, **kwargs):
        max_pages = kwargs['max_pages']  # read first: the base method removes it
        items = super().paginate_request(retrieval_method, **kwargs)
        if len(items) >= max_pages:
            self.reached_page_cap = True
        return items

    def with_retries(self, call, **options):
        """`call` under the retry policy of the page listing."""
        return retry(reraise=True, stop=stop_after_attempt(self.number_of_retries),
                     wait=wait_exponential(multiplier=1, min=self.min_retry_seconds, max=self.max_retry_seconds),
                     **options)(call)

    def read_unless_gone(self, page_id: str, expand: str, status: Optional[str] = None) -> List[dict]:
        """A list with the answer for `page_id`, empty only on a 404. Any other failure raises after the retries.

        Without a `status`, the client reads current pages only.
        """
        read_page = self.with_retries(self.confluence.get_page_by_id, retry=retry_if_exception(
            lambda error: isinstance(error, Exception) and _error_status(error) != 404))
        wanted = {'status': status} if status else {}
        try:
            return [read_page(page_id=page_id, expand=expand, **wanted)]
        except Exception as error:
            if _error_status(error) != 404:
                raise
            return []

    def filters_cover(self, page: dict) -> bool:
        """False only when `page`, or a search for it, shows that no saved filter covers it now.

        The space and the labels are read from the page, because a search can lag behind the source. A CQL
        filter can only be asked by a search, here limited to the page. A search does not return a page
        that is not current, so it shows nothing about one. A failed call or a missing field raises.
        """
        if self.space_key:  # set only when the space is the one filter
            return page['space']['key'].casefold() == str(self.space_key).casefold()
        page_id = str(page['id'])
        # An index run moves a saved id that answered 404 out of `page_ids`; it is still a saved filter
        if page_id in map(str, [*(self.page_ids or ()), *self.skipped_page_ids]):
            return True
        if self.label:
            labels = page['metadata']['labels']
            if any(label['name'].casefold() == str(self.label).casefold() for label in labels['results']):
                return True
            if labels.get('_links', {}).get('next'):
                return True  # the answer holds only some labels of the page
        if not self.cql:
            return False
        if page.get('status') != 'current':
            return True
        condition = self._split_order_by(self.cql)[0]
        answer = self.with_retries(self.confluence.get)('rest/api/content/search', params={
            'cql': f'id={self._cql_quote(page_id)} AND ({condition})', 'limit': 1,
            'includeArchivedSpaces': bool(self.include_archived_content)})
        # Only an empty list shows that the search found no page. A missing or null `results` does not.
        return answer['results'] != []

    def _lazy_load(self, **kwargs) -> Iterator[Document]:
        """The upstream load, without the saved page ids that Confluence answers with 404.

        The upstream load stops on the first such id, so each saved id is read once before it starts.
        A page search is not used for this: it can still return a page that is gone.
        The skipped ids are kept in `skipped_page_ids` for the run report.
        """
        if self.page_ids:
            present = []
            for page_id in self.page_ids:
                if self.read_unless_gone(page_id, 'version'):
                    present.append(page_id)
                else:
                    self.skipped_page_ids.append(page_id)
                    logger.warning("A saved Confluence page id answers 404, so the index run skips it")
            self.page_ids = present
            if not (present or self.label or self.cql):
                return  # the upstream load refuses to run without a filter
        yield from super()._lazy_load(**kwargs)

    def list_pages(self, page_size: int):
        """The pages of the saved filters without their bodies, as (pages, failed filters, page cap reached).

        Space and CQL filters are listed by the call the index run makes. A saved page id is read on its
        own, as the index run reads it. The ids of a label are looked up by an id search; an id that the
        search misses is read on its own. A refused call (401 or 403) raises. Any other failure drops the
        pages of that filter, so the caller can report an incomplete listing. A label id that cannot be
        found is reported the same way.
        """
        sizes = {'limit': page_size, 'max_pages': self.max_pages}
        pages, label_ids, failed = [], [], []

        def read(name, call, into=pages):
            try:
                into.extend(call())
            except Exception as error:
                if _error_status(error) in (401, 403):
                    raise
                logger.warning("A Confluence page listing call failed")
                failed.append(name)

        if self.space_key:
            read('space', lambda: self.paginate_request(
                self.confluence.get_all_pages_from_space, space=self.space_key, expand=LISTING_EXPAND,
                status='any' if self.include_archived_content else 'current', **sizes))
        if self.cql:
            read('CQL', lambda: self.paginate_request(
                self._search_content_by_cql, cql=self.cql, expand=LISTING_EXPAND,
                include_archived_spaces=self.include_archived_content, **sizes))
        if self.label:
            read('label', lambda: [page['id'] for page in self.paginate_request(
                self.confluence.get_all_pages_by_label, label=self.label, **sizes)], into=label_ids)

        def look_up_label_pages():
            wanted = list(dict.fromkeys(map(str, label_ids)))
            found = self._look_up_pages(wanted, page_size)
            if set(wanted) - {str(page['id']) for page in found}:
                failed.append('label')  # the index run stops on a label id that answers 404
            return found

        if self.page_ids:
            read('page id', lambda: [page for page_id in dict.fromkeys(map(str, self.page_ids))
                                     for page in self.read_unless_gone(page_id, LISTING_EXPAND)])
        if label_ids:
            read('label', look_up_label_pages)
        unique = {str(page['id']): page for page in pages}
        return list(unique.values()), failed, self.reached_page_cap

    def _look_up_pages(self, page_ids: List[str], page_size: int) -> List[dict]:
        """The pages of `page_ids` that still exist. No page cap applies: the index run reads every id."""
        search = self.with_retries(self._search_content_by_cql)
        pages = []
        for start in range(0, len(page_ids), page_size):
            chunk = page_ids[start:start + page_size]
            cql = f'id in ({",".join(map(self._cql_quote, chunk))})'
            next_url = ''
            # paginate_request picks cursor or offset paging from self.cql, so the next links are followed here.
            # A correct server never needs more answers than ids, so a repeated next link ends here too.
            for _ in chunk:
                found, next_url = search(cql=cql, include_archived_spaces=True, next_url=next_url,
                                         limit=page_size, expand=LISTING_EXPAND)
                pages.extend(found)
                if not (found and next_url):
                    break
        found_ids = {str(page['id']) for page in pages}
        # A search can lag behind the source, so only a 404 on the page itself shows that it is gone
        for page_id in (page_id for page_id in page_ids if page_id not in found_ids):
            pages.extend(self.read_unless_gone(page_id, LISTING_EXPAND))
        return pages

    def __perform_llm_prediction_for_image(self, image: Image) -> str:
        byte_array, image_format = encode_image_for_llm(image)
        base64_string = bytes_to_base64(byte_array)
        result = self.llm.invoke([
            HumanMessage(
                content=[
                    {"type": "text", "text": self.prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/{image_format};base64,{base64_string}"},
                    },
                ]
            )
        ])
        return result.content

    def process_attachment(
        self,
        page_id: str,
        ocr_languages: Optional[str] = None,
    ) -> List[str]:
        """
        Process attachments from a Confluence page and extract text from them.
        Note: if the attachment is corrupted, it will be skipped and an error will be logged.
        """

        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            raise ImportError(
                "`Pillow` package not found, " "please run `pip install Pillow`"
            )

        attachments = self.confluence.get_attachments_from_content(page_id)["results"]
        texts = []
        for attachment in attachments:
            media_type = attachment["metadata"]["mediaType"]
            # utilize adjusted URL from Confluence instance for attachment download URL
            absolute_url = self.confluence.url + attachment["_links"]["download"]
            title = attachment["title"]
            try:
                if media_type == "application/pdf":
                    text = title + self.process_pdf(absolute_url, ocr_languages)
                elif (
                    media_type == "image/png"
                    or media_type == "image/jpg"
                    or media_type == "image/jpeg"
                ):
                    text = title + self.process_image(absolute_url, ocr_languages)
                elif (
                    media_type == "application/vnd.openxmlformats-officedocument"
                    ".wordprocessingml.document"
                ):
                    text = title + self.process_doc(absolute_url)
                elif media_type == "application/vnd.ms-excel":
                    text = title + self.process_xls(absolute_url)
                # TODO review usage
                # elif media_type == "image/svg+xml":
                #     text = title + self.process_svg(absolute_url, ocr_languages)
                else:
                    continue
                texts.append(text)
            except requests.HTTPError as e:
                if e.response.status_code == 404:
                    print(f"Attachment not found at {absolute_url}")  # noqa: T201
                    continue
                else:
                    raise
            except Exception as e:
                print(f"Error processing attachment {absolute_url}: {e}")
                continue
        return texts

    def process_pdf(
            self,
            link: str,
            ocr_languages: Optional[str] = None,
    ) -> str:
        if self.bins_with_llm and self.llm:
            response = self.confluence.request(path=link, absolute=True)
            text = ""

            if (
                    response.status_code != 200
                    or response.content == b""
                    or response.content is None
            ):
                return text
            try:
                images = convert_from_bytes(response.content)
            except ValueError:
                return text

            for i, image in enumerate(images):
                result = self.__perform_llm_prediction_for_image(image)
                text += f"Page {i + 1}:\n{result}\n\n"
            return text
        else:
            return super().process_pdf(link, ocr_languages)

    def process_image(
            self,
            link: str,
            ocr_languages: Optional[str] = None,
    ) -> str:
        if self.bins_with_llm and self.llm:
            response = self.confluence.request(path=link, absolute=True)
            text = ""

            if (
                    response.status_code != 200
                    or response.content == b""
                    or response.content is None
            ):
                return text
            try:
                image = Image.open(BytesIO(response.content))
            except OSError:
                return text
            result = self.__perform_llm_prediction_for_image(image)
            return result
        else:
            return super().process_image(link, ocr_languages)

    def process_page(self, page: dict, include_attachments: bool, include_comments: bool, include_labels: bool,
                     content_format: ContentFormat, ocr_languages: Optional[str] = None,
                     keep_markdown_format: Optional[bool] = False, keep_newlines: bool = False) -> Document:
        if not page.get("title"):
            # if 'include_restricted_content' set to True, draft pages are loaded and can have no title
            page["title"] = "Untitled"
        return super().process_page(page, include_attachments, include_comments, include_labels, content_format,
                                    ocr_languages, keep_markdown_format, keep_newlines)

    # TODO review usage
    # def process_svg(
    #         self,
    #         link: str,
    #         ocr_languages: Optional[str] = None,
    # ) -> str:
    #     if self.bins_with_llm and self.llm:
    #         response = self.confluence.request(path=link, absolute=True)
    #         text = ""
    # 
    #         if (
    #                 response.status_code != 200
    #                 or response.content == b""
    #                 or response.content is None
    #         ):
    #             return text
    # 
    #         drawing = svg2rlg(BytesIO(response.content))
    # 
    #         img_data = BytesIO()
    #         renderPM.drawToFile(drawing, img_data, fmt="PNG")
    #         img_data.seek(0)
    #         image = Image.open(img_data)
    #         result = self.__perform_llm_prediction_for_image(image)
    #         return result
    #     else:
    #         return super().process_svg(link, ocr_languages)
