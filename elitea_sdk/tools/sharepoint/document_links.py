"""Read the web links of a PDF, Word, PowerPoint or Excel file.

Office files are read as a stream of XML elements: a large sheet takes little memory, and the reading
order and repeated links stay as they are in the file. Nothing that a link points to is opened.
"""
import io
import logging
import posixpath
import re
import time
import zipfile
import zlib
from typing import Optional
from urllib.parse import urlsplit
from xml.etree import ElementTree

logger = logging.getLogger(__name__)

READABLE_EXTENSIONS = ('.pdf', '.docx', '.pptx', '.xlsx')
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_UNPACKED_BYTES = 200 * 1024 * 1024
MAX_LINKS_PER_FILE = 500
MAX_URL_CHARS = 4096  # one reply carries up to MAX_LINKS_PER_FILE addresses of each file
MAX_SHEET_NAME_CHARS = 255  # repeated on every link of the sheet
MAX_KEPT_ITEMS = 100_000  # elements, shared formulas or open field parts of an Office part held at once

_CHUNK_BYTES = 1 << 16
_COMPOUND_FILE = bytes.fromhex('d0cf11e0a1b11ae1')
_TYPED_URL = re.compile(r'https?://[^\s<>"]+', re.IGNORECASE)
_TYPED_TRAILING = '.,;:!?\'")]}>»”’'
_FIELD_URL = re.compile(r'\s*HYPERLINK\s+(?:"([^"]*)"|([^\s"\\]+))', re.IGNORECASE)
_FIELD_ANCHOR = re.compile(r'\\l\s+"([^"]*)"')
# Only a whole text argument counts: "https://host/"&A1 is a part of an address
_FORMULA_URL = re.compile(r'\bHYPERLINK\(\s*"((?:[^"]|"")*)"\s*[,)]', re.IGNORECASE)


class _Unreadable(Exception):
    """The file gives no links; the message is the error code of the reply."""


class _Full(Exception):
    """The file holds more links than one reply carries."""


def _check_deadline(deadline: Optional[float]) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise _Unreadable('too_slow')


def _is_web(url: str) -> bool:
    if len(url) > MAX_URL_CHARS or re.search(r'[\x00-\x1f\x7f]', url):
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme in ('http', 'https') and bool(parts.netloc)


def _with_anchor(url: str, anchor: Optional[str]) -> str:
    """Office files keep the part behind '#' apart from the address."""
    return f'{url}#{anchor}' if anchor and '#' not in url else url


class _Links:
    def __init__(self):
        self.found = []

    def add(self, url: str, kind: str, page: Optional[int] = None, sheet: Optional[str] = None) -> None:
        url = url.strip()
        if not _is_web(url):
            return
        if len(self.found) >= MAX_LINKS_PER_FILE:
            raise _Full
        self.found.append({'url': url, 'page': page, 'sheet': sheet, 'kind': kind})


class _XmlReader:
    """A parser target that sees each element of a part once and keeps no tree."""

    text_of = ''  # local name of the element whose text the reader needs

    def __init__(self):
        self._hidden = 0
        self._text = None

    def doctype(self, *_):
        raise _Unreadable('corrupt')  # Office parts have no DTD, so no entity is ever declared or loaded

    def start(self, tag, attributes):
        name = tag.rpartition('}')[2]
        if self._hidden or name == 'Fallback':  # a fallback repeats its sibling, for example a text box
            self._hidden += 1
            return
        if name == self.text_of:
            self._text = []
        named = {}
        for key, value in attributes.items():
            namespace, _, local = key.rpartition('}')
            named[f'r:{local}' if namespace.endswith('relationships') else local] = value
        self.opened(name, named)

    def data(self, data):
        if self._text is not None and not self._hidden:
            self._text.append(data)

    def end(self, tag):
        if self._hidden:
            self._hidden -= 1
            return
        name = tag.rpartition('}')[2]
        text = ''
        if name == self.text_of and self._text is not None:
            text, self._text = ''.join(self._text), None
        self.closed(name, text)

    def close(self):
        pass

    def opened(self, name: str, attributes: dict) -> None:
        pass

    def closed(self, name: str, text: str) -> None:
        pass


def _parse(archive: zipfile.ZipFile, part: str, reader: _XmlReader, deadline: Optional[float]) -> _XmlReader:
    parser = ElementTree.XMLParser(target=reader)
    with archive.open(part) as stream:
        while chunk := stream.read(_CHUNK_BYTES):
            _check_deadline(deadline)
            parser.feed(chunk)
    parser.close()
    return reader


class _Elements(_XmlReader):
    """The attributes of each element of one name."""

    def __init__(self, element: str):
        super().__init__()
        self.element = element
        self.found = []

    def opened(self, name, attributes):
        if name == self.element:
            if len(self.found) >= MAX_KEPT_ITEMS:
                raise _Unreadable('too_large')
            self.found.append(attributes)


def _relations(archive: zipfile.ZipFile, part: str, deadline: Optional[float]) -> dict:
    """The relationships of a part as id -> (type, target, external); '' is the package itself."""
    folder, name = posixpath.split(part)
    path = posixpath.join(folder, '_rels', f'{name}.rels')
    try:
        archive.getinfo(path)
    except KeyError:
        return {}
    relations = {}
    for attributes in _parse(archive, path, _Elements('Relationship'), deadline).found:
        target = attributes.get('Target', '')
        external = attributes.get('TargetMode') == 'External'
        if not external:
            target = posixpath.normpath(posixpath.join(folder, target)).lstrip('/')
        relations[attributes.get('Id')] = (attributes.get('Type', '').rpartition('/')[2], target, external)
    return relations


def _addresses(relations: dict) -> dict:
    return {key: target for key, (kind, target, external) in relations.items() if external and kind == 'hyperlink'}


def _main_part(archive: zipfile.ZipFile, deadline: Optional[float]) -> str:
    for kind, target, _ in _relations(archive, '', deadline).values():
        if kind == 'officeDocument':
            return target
    raise _Unreadable('corrupt')


class _WordPart(_XmlReader):
    text_of = 'instrText'

    def __init__(self, addresses: dict, links: _Links):
        super().__init__()
        self.addresses = addresses
        self.links = links
        self.fields = []  # per open field the pieces of its instruction, or None once it is read
        self.kept = 0  # open fields and the instruction pieces they hold
        self.around = None  # address of the hyperlink that holds the current elements
        self.in_drawing_properties = False

    def opened(self, name, attributes):
        if name == 'hyperlink' and (url := self.addresses.get(attributes.get('r:id'))):
            self.around = url
            self.links.add(_with_anchor(url, attributes.get('anchor')), 'hyperlink')
        elif name == 'docPr':
            self.in_drawing_properties = True
        elif name == 'hlinkClick' and self.in_drawing_properties:
            # A click on a picture or shape. Word repeats it on the inner picture, which is not read
            url = self.addresses.get(attributes.get('r:id'))
            if url and url != self.around:
                self.links.add(url, 'hyperlink')
        elif name == 'fldSimple':
            self._read_field(attributes.get('instr', ''))
        elif name == 'fldChar':
            mark = attributes.get('fldCharType')
            if mark == 'begin':
                self._count_kept()
                self.fields.append([])
            elif self.fields:  # 'separate' or 'end': the instruction is complete
                if self.fields[-1] is not None:
                    self._read_field(''.join(self.fields[-1]))
                    self.kept -= len(self.fields[-1])
                    self.fields[-1] = None
                if mark == 'end':
                    self.fields.pop()
                    self.kept -= 1

    def _count_kept(self) -> None:
        self.kept += 1
        if self.kept > MAX_KEPT_ITEMS:
            raise _Unreadable('too_large')

    def closed(self, name, text):
        if name == 'instrText' and self.fields and self.fields[-1] is not None:
            self._count_kept()
            self.fields[-1].append(text)
        elif name == 'hyperlink':
            self.around = None
        elif name == 'docPr':
            self.in_drawing_properties = False

    def _read_field(self, instruction: str) -> None:
        if match := _FIELD_URL.match(instruction):
            anchor = _FIELD_ANCHOR.search(instruction)
            self.links.add(_with_anchor(match[1] or match[2] or '', anchor and anchor[1]), 'hyperlink')


def _read_docx(archive: zipfile.ZipFile, links: _Links, deadline: Optional[float]) -> None:
    main = _main_part(archive, deadline)
    relations = _relations(archive, main, deadline).values()
    others = [target for wanted in ('footnotes', 'endnotes', 'header', 'footer', 'comments')
              for kind, target, external in relations if kind == wanted and not external]
    for part in dict.fromkeys([main, *others]):
        addresses = _addresses(_relations(archive, part, deadline))
        _parse(archive, part, _WordPart(addresses, links), deadline)


def _listed_parts(archive: zipfile.ZipFile, element: str, deadline: Optional[float]) -> list:
    """(part, name) of each slide or sheet, in the order the file shows them."""
    main = _main_part(archive, deadline)
    relations = _relations(archive, main, deadline)
    parts = {}
    for attributes in _parse(archive, main, _Elements(element), deadline).found:
        # The sections of a presentation list their slides again, with no relationship id
        if 'r:id' in attributes:
            # One part is read once, however often it is listed
            parts.setdefault(relations[attributes['r:id']][1], attributes.get('name'))
    return list(parts.items())


class _Slide(_XmlReader):
    def __init__(self, addresses: dict, links: _Links, number: int):
        super().__init__()
        self.addresses = addresses
        self.links = links
        self.number = number
        self.in_run = self.in_end_mark = False
        self.previous = self.current = None  # link id of the run before and of this run

    def opened(self, name, attributes):
        if name == 'p':
            self.previous = self.current = None
        elif name in ('r', 'fld'):
            self.in_run, self.current = True, None
        elif name == 'endParaRPr':
            self.in_end_mark = True  # formatting of the paragraph end, which shows no text
        elif name == 'hlinkClick' and not self.in_end_mark:
            key = attributes.get('r:id')
            if self.in_run:
                self.current = key
                if key == self.previous:  # one link that formatting splits into several runs
                    return
            if url := self.addresses.get(key):
                self.links.add(url, 'hyperlink', page=self.number)

    def closed(self, name, text):
        if name in ('r', 'fld'):
            self.in_run, self.previous = False, self.current
        elif name == 'endParaRPr':
            self.in_end_mark = False


def _read_pptx(archive: zipfile.ZipFile, links: _Links, deadline: Optional[float]) -> None:
    for number, (part, _) in enumerate(_listed_parts(archive, 'sldId', deadline), start=1):
        addresses = _addresses(_relations(archive, part, deadline))
        _parse(archive, part, _Slide(addresses, links, number), deadline)


class _Sheet(_XmlReader):
    text_of = 'f'

    def __init__(self, addresses: dict):
        from openpyxl.utils.cell import coordinate_to_tuple

        super().__init__()
        self.position = coordinate_to_tuple
        self.addresses = addresses
        self.cells = {}  # (row, column, url) -> kind: a formula and a hyperlink of one address are one link
        self.shared = {}
        self.row = self.column = 0
        self.in_cell = False
        self.formula = None

    def opened(self, name, attributes):
        if name == 'row':
            self.row, self.column = int(attributes.get('r', self.row + 1)), 0
        elif name == 'c':
            self.in_cell = True
            self.column = self.position(attributes['r'])[1] if 'r' in attributes else self.column + 1
        elif name == 'f' and self.in_cell:
            self.formula = attributes
        elif name == 'hyperlink' and (url := self.addresses.get(attributes.get('r:id'))):
            row, column = self.position(attributes['ref'].split(':')[0])
            self._keep(row, column, _with_anchor(url, attributes.get('location')), 'hyperlink')

    def closed(self, name, text):
        if name == 'c':
            self.in_cell = False
        elif name == 'f' and self.formula is not None:
            urls = [url.replace('""', '"') for url in _FORMULA_URL.findall(text)]
            if self.formula.get('t') == 'shared':  # the cells that share a formula carry no text of their own
                urls = self._shared_urls(self.formula.get('si'), text, urls)
            # Many cells can refer to one long list, so a full sheet does not walk it again
            if len(self.cells) <= MAX_LINKS_PER_FILE:
                for url in urls:
                    self._keep(self.row, self.column, url, 'formula')
            self.formula = None

    def _shared_urls(self, index: Optional[str], text: str, urls: list) -> list:
        """The addresses of a shared formula: the cell that has the text sets them for the others."""
        if not text:
            return self.shared.get(index, [])
        if index not in self.shared and len(self.shared) >= MAX_KEPT_ITEMS:
            raise _Unreadable('too_large')
        # Each referring cell walks this list: keep only what can give a link, and one over the limit
        # so that a cut is still reported
        web = dict.fromkeys(filter(_is_web, map(str.strip, urls)))
        return self.shared.setdefault(index, list(web)[:MAX_LINKS_PER_FILE + 1])

    def _keep(self, row: int, column: int, url: str, kind: str) -> None:
        key = (row, column, url.strip())
        # A kept address is known to be a web address, so a repeated cell does not check it again
        if key in self.cells or (len(self.cells) <= MAX_LINKS_PER_FILE and _is_web(key[2])):
            self.cells[key] = kind


def _read_xlsx(archive: zipfile.ZipFile, links: _Links, deadline: Optional[float]) -> None:
    for part, name in _listed_parts(archive, 'sheet', deadline):
        name = name and name[:MAX_SHEET_NAME_CHARS]
        sheet = _parse(archive, part, _Sheet(_addresses(_relations(archive, part, deadline))), deadline)
        # The hyperlinks of a sheet come behind all its cells
        for (_, _, url), kind in sorted(sheet.cells.items(), key=lambda item: item[0][:2]):
            links.add(url, kind, sheet=name)


def _without_punctuation(url: str) -> str:
    """Drop the punctuation of the sentence around a typed address; a bracket that the address opens stays."""
    extra = {close: url.count(close) - url.count(opening) for opening, close in ('()', '[]', '{}')}
    end = len(url)
    while end and url[end - 1] in _TYPED_TRAILING:
        last = url[end - 1]
        if last in extra:
            if extra[last] <= 0:
                break
            extra[last] -= 1
        end -= 1
    return url[:end]


def _read_pdf(content: bytes, links: _Links, deadline: Optional[float]) -> None:
    import pymupdf  # tools extra: the module still loads without it

    try:
        with pymupdf.open(stream=content, filetype='pdf') as document:
            if document.needs_pass:
                raise _Unreadable('encrypted')
            if not document.page_count:
                raise _Unreadable('corrupt')
            for number, page in enumerate(document, start=1):
                _check_deadline(deadline)
                # Not the page_links of the PDF loader: it compares each link with each word, with no deadline
                found = [(link['from'], link['uri'], 'hyperlink') for link in page.get_links() if 'uri' in link]
                areas = [area for area, _, _ in found]
                for word in page.get_text('words'):
                    _check_deadline(deadline)
                    if not (urls := _TYPED_URL.findall(word[4])):
                        continue
                    # Link areas are on the page as shown; word boxes are on the page before its rotation
                    box = pymupdf.Rect(word[:4]) * page.rotation_matrix
                    if not any((box.tl + box.br) / 2 in area for area in areas):  # else it is the text of a link
                        found += [(box, _without_punctuation(url), 'text') for url in urls]
                for _, url, kind in sorted(found, key=lambda item: (round(item[0].y0 + item[0].y1), item[0].x0)):
                    links.add(url, kind, page=number)
    except (pymupdf.FileDataError, pymupdf.mupdf.FzErrorFormat, pymupdf.mupdf.FzErrorSyntax) as error:
        raise _Unreadable('corrupt') from error


_OFFICE_READERS = {'.docx': _read_docx, '.pptx': _read_pptx, '.xlsx': _read_xlsx}


def _read_office(content: bytes, extension: str, links: _Links, deadline: Optional[float]) -> None:
    # A password turns an Office file into a compound file that holds the package encrypted
    if content.startswith(_COMPOUND_FILE) and 'EncryptedPackage'.encode('utf-16-le') in content:
        raise _Unreadable('encrypted')
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        entries = archive.infolist()
        if sum(entry.file_size for entry in entries) > MAX_UNPACKED_BYTES:
            raise _Unreadable('too_large')
        if any(entry.flag_bits & 0x1 for entry in entries):
            raise _Unreadable('encrypted')
        # Office uses no other method, and zipfile does not bound the memory that the others unpack into
        if any(entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) for entry in entries):
            raise _Unreadable('corrupt')
        _OFFICE_READERS[extension](archive, links, deadline)


def read_document_links(file_name: str, content: bytes, deadline: Optional[float] = None) -> dict:
    """The http and https links of one file, in document order, repeated links included.

    `deadline` is a time.monotonic() value. Returns {'links': [{'url', 'page', 'sheet', 'kind'}],
    'truncated': bool, 'error': None or unsupported, too_large, too_slow, encrypted, corrupt, failed}.
    `page` is the PDF page or the slide, `kind` is hyperlink, text or formula. With an error there are no links.
    """
    extension = posixpath.splitext(file_name)[1].lower()
    links = _Links()
    truncated, error = False, None
    try:
        if extension not in READABLE_EXTENSIONS:
            raise _Unreadable('unsupported')
        if len(content) > MAX_FILE_BYTES:
            raise _Unreadable('too_large')
        _check_deadline(deadline)
        if extension == '.pdf':
            _read_pdf(content, links, deadline)
        else:
            _read_office(content, extension, links, deadline)
    except _Full:
        truncated = True
    except _Unreadable as unreadable:
        error = str(unreadable)
    except (zipfile.BadZipFile, zlib.error, ElementTree.ParseError, EOFError, LookupError, ValueError):
        error = 'corrupt'
    except Exception as unexpected:  # noqa: BLE001 - one file must not stop the others; it is read again later
        logger.warning("Reading the links of a document failed: %s", type(unexpected).__name__)
        error = 'failed'
    return {'links': [] if error else links.found, 'truncated': truncated, 'error': error}
