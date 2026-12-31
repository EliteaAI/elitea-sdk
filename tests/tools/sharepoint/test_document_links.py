"""The web links that read_document_links finds in PDF, Word, PowerPoint and Excel files."""
import io
import logging
import time
import zipfile

import docx
import openpyxl
import pptx
import pymupdf
import pytest
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pptx.util import Inches

from elitea_sdk.tools.sharepoint import document_links
from elitea_sdk.tools.sharepoint.document_links import read_document_links

PAGE = 'https://example.atlassian.net/wiki/spaces/KB/pages/12345/Design'
SHORT = 'https://example.atlassian.net/wiki/x/OTAAAQ'
OTHER = 'https://example.com/other'
TYPES = ['pdf', 'docx', 'pptx', 'xlsx']

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
S = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
MC = 'http://schemas.openxmlformats.org/markup-compatibility/2006'
PACKAGE_RELS = 'http://schemas.openxmlformats.org/package/2006/relationships'


def _saved(document) -> bytes:
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _docx_link(document, paragraph, text, url):
    element = OxmlElement('w:hyperlink')
    element.set(qn('r:id'), document.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = OxmlElement('w:r')
    words = OxmlElement('w:t')
    words.text = text
    run.append(words)
    element.append(run)
    paragraph._p.append(element)


def _build(extension, links) -> bytes:
    """A file of one type that holds each (text, url) pair as a hyperlink behind the text."""
    if extension == 'pdf':
        with pymupdf.open() as document:
            page = document.new_page()
            for line, (text, url) in enumerate(links):
                top = 72 + 24 * line
                page.insert_text((72, top), text)
                area = pymupdf.Rect(72, top - 11, 520, top + 3)
                page.insert_link({'kind': pymupdf.LINK_URI, 'from': area, 'uri': url})
            return document.tobytes()
    if extension == 'docx':
        document = docx.Document()
        for text, url in links:
            _docx_link(document, document.add_paragraph('See '), text, url)
        return _saved(document)
    if extension == 'pptx':
        deck = pptx.Presentation()
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        frame = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(4)).text_frame
        for text, url in links:
            run = frame.add_paragraph().add_run()
            run.text = text
            run.hyperlink.address = url
        return _saved(deck)
    book = openpyxl.Workbook()
    book.active.title = 'Links'
    for row, (text, url) in enumerate(links, start=1):
        cell = book.active.cell(row, 1, text)
        cell.hyperlink = url
    return _saved(book)


def _package(main, parts, relations=None) -> bytes:
    """A hand-built Office package: `relations` maps a part to (id, type, target, external) tuples."""
    relations = {'': [('rId1', 'officeDocument', main, False)], **(relations or {})}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for part, body in parts.items():
            archive.writestr(part, body)
        for part, rows in relations.items():
            folder, _, name = part.rpartition('/')
            body = ''.join(
                f'<Relationship Id="{key}" Type="{R}/{kind}" Target="{target}"'
                f'{" TargetMode=" + chr(34) + "External" + chr(34) if external else ""}/>'
                for key, kind, target, external in rows)
            archive.writestr(f'{folder + "/" if folder else ""}_rels/{name}.rels',
                             f'<Relationships xmlns="{PACKAGE_RELS}">{body}</Relationships>')
    return buffer.getvalue()


def _word(body) -> bytes:
    return f'<w:document xmlns:w="{W}" xmlns:r="{R}" xmlns:mc="{MC}"><w:body>{body}</w:body></w:document>'.encode()


def _sheet(cells, hyperlinks='') -> str:
    return (f'<worksheet xmlns="{S}" xmlns:r="{R}"><sheetData>{cells}</sheetData>'
            f'<hyperlinks>{hyperlinks}</hyperlinks></worksheet>')


def _workbook(sheet_xml, relations=(), name='Data') -> bytes:
    book = (f'<workbook xmlns="{S}" xmlns:r="{R}"><sheets><sheet name="{name}" sheetId="1" r:id="s1"/></sheets>'
            '</workbook>')
    return _package('xl/workbook.xml', {'xl/workbook.xml': book, 'xl/worksheets/sheet1.xml': sheet_xml}, {
        'xl/workbook.xml': [('s1', 'worksheet', 'worksheets/sheet1.xml', False)],
        'xl/worksheets/sheet1.xml': list(relations),
    })


def _urls(result) -> list:
    assert result['error'] is None
    return [link['url'] for link in result['links']]


@pytest.mark.parametrize('extension', TYPES)
def test_three_links_to_one_page_are_all_returned(extension):
    content = _build(extension, [(PAGE, PAGE), (SHORT, SHORT), ('the design page', PAGE)])

    result = read_document_links(f'notes.{extension}', content)

    assert _urls(result) == [PAGE, SHORT, PAGE]
    assert result['truncated'] is False


@pytest.mark.parametrize('extension, page, sheet', [
    ('pdf', 1, None), ('docx', None, None), ('pptx', 1, None), ('xlsx', None, 'Links')])
def test_hidden_hyperlinks_of_each_file_type_are_returned(extension, page, sheet):
    content = _build(extension, [('read this', PAGE), ('and this one', OTHER)])

    result = read_document_links(f'/Shared Documents/Заметки.{extension.upper()}', content)

    assert result == {'links': [
        {'url': PAGE, 'page': page, 'sheet': sheet, 'kind': 'hyperlink'},
        {'url': OTHER, 'page': page, 'sheet': sheet, 'kind': 'hyperlink'},
    ], 'truncated': False, 'error': None}


@pytest.mark.parametrize('extension', TYPES)
def test_only_web_addresses_are_returned(extension):
    content = _build(extension, [
        ('mail', 'mailto:someone@example.com'), ('share', 'file:///srv/share/a.txt'),
        ('ftp', 'ftp://example.com/a'), ('no host', 'https://'), ('upper', 'HTTPS://EXAMPLE.COM/A'),
        ('plain', 'http://example.com/a?q=1&r=2#part')])

    result = read_document_links(f'a.{extension}', content)

    assert _urls(result) == ['HTTPS://EXAMPLE.COM/A', 'http://example.com/a?q=1&r=2#part']


@pytest.mark.parametrize('extension', TYPES)
def test_links_over_the_limit_are_cut_and_reported(extension, monkeypatch):
    monkeypatch.setattr(document_links, 'MAX_LINKS_PER_FILE', 2)
    links = [('one', PAGE), ('mail', 'mailto:a@example.com'), ('two', OTHER)]

    at_limit = read_document_links(f'a.{extension}', _build(extension, links))
    over_limit = read_document_links(f'a.{extension}', _build(extension, [*links, ('three', SHORT)]))

    assert (_urls(at_limit), at_limit['truncated']) == ([PAGE, OTHER], False)
    assert (_urls(over_limit), over_limit['truncated']) == ([PAGE, OTHER], True)


def _typed_pdf(lines, links=(), rotation=0) -> bytes:
    with pymupdf.open() as document:
        page = document.new_page()
        for line, text in enumerate(lines):
            page.insert_text((72, 72 + 24 * line), text, fontsize=9)
        for line, url in links:
            area = pymupdf.Rect(70, 63 + 24 * line, 560, 75 + 24 * line)
            page.insert_link({'kind': pymupdf.LINK_URI, 'from': area, 'uri': url})
        page.set_rotation(rotation)
        return document.tobytes()


def test_typed_addresses_of_a_pdf_are_returned_without_sentence_punctuation():
    content = _typed_pdf([
        f'Read {PAGE}, then (see {OTHER}/a_(draft)).', 'Also <http://example.com/b>. And "https://example.com/c"!',
        'Not an address: https:// and example.com/d'])

    result = read_document_links('a.pdf', content)

    assert _urls(result) == [PAGE, f'{OTHER}/a_(draft)', 'http://example.com/b', 'https://example.com/c']
    assert {link['kind'] for link in result['links']} == {'text'}


@pytest.mark.parametrize('rotation', [0, 90])
def test_a_typed_address_under_its_own_hyperlink_is_one_link(rotation):
    content = _typed_pdf([PAGE, f'typed again {PAGE}'], links=[(0, PAGE)], rotation=rotation)

    result = read_document_links('a.pdf', content)

    assert sorted((link['url'], link['kind']) for link in result['links']) == [(PAGE, 'hyperlink'), (PAGE, 'text')]


def test_pdf_links_keep_the_page_and_the_reading_order():
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), 'no links here')
        page = document.new_page()
        page.insert_text((72, 72), f'first {OTHER}')
        page.insert_text((72, 120), 'below')
        page.insert_link({'kind': pymupdf.LINK_URI, 'from': pymupdf.Rect(72, 108, 200, 123), 'uri': SHORT})
        page.insert_link({'kind': pymupdf.LINK_GOTO, 'from': pymupdf.Rect(72, 200, 200, 220), 'page': 0})
        content = document.tobytes()

    result = read_document_links('a.pdf', content)

    assert [(link['url'], link['page'], link['kind']) for link in result['links']] == [
        (OTHER, 2, 'text'), (SHORT, 2, 'hyperlink')]


def test_word_hyperlink_fields_are_returned():
    def char(kind):
        return f'<w:r><w:fldChar w:fldCharType="{kind}"/></w:r>'

    def instruction(text):
        return f'<w:r><w:instrText xml:space="preserve">{text}</w:instrText></w:r>'

    body = (
        f'<w:p><w:fldSimple w:instr=\' HYPERLINK "{PAGE}" \\l "Part 2" \'/></w:p>'
        f'<w:p>{char("begin")}{instruction(" HYPERL")}{instruction(f"INK {OTHER} ")}{char("separate")}'
        f'<w:r><w:t>behind text</w:t></w:r>{char("end")}</w:p>'
        # a field inside the result of another field, and one with no separator
        f'<w:p>{char("begin")}{instruction(" TOC ")}{char("separate")}{char("begin")}'
        f'{instruction(f"HYPERLINK &quot;{SHORT}&quot;")}{char("end")}{char("end")}</w:p>'
        # a link to a bookmark of the same document, and a stray end
        f'<w:p>{char("begin")}{instruction(" HYPERLINK \\l &quot;_Toc1&quot; ")}{char("end")}{char("end")}</w:p>')
    content = _package('word/document.xml', {'word/document.xml': _word(body)})

    result = read_document_links('a.docx', content)

    assert _urls(result) == [f'{PAGE}#Part 2', OTHER, SHORT]


def test_word_links_of_headers_notes_and_bookmarks_are_returned_once():
    body = (
        '<w:p><w:hyperlink w:anchor="_Toc1"/><w:hyperlink r:id="h1" w:anchor="section"/></w:p>'
        '<mc:AlternateContent><mc:Choice><w:p><w:hyperlink r:id="h2"/></w:p></mc:Choice>'
        '<mc:Fallback><w:p><w:hyperlink r:id="h2"/></w:p></mc:Fallback></mc:AlternateContent>'
        '<w:p><w:hyperlink r:id="missing"/><w:hyperlink r:id="img"/><w:hyperlink r:id="h1"/></w:p>')
    note = f'<w:footnotes xmlns:w="{W}" xmlns:r="{R}"><w:hyperlink r:id="h1"/></w:footnotes>'
    header = f'<w:hdr xmlns:w="{W}" xmlns:r="{R}"><w:hyperlink r:id="h1"/></w:hdr>'
    content = _package(
        'word/document.xml',
        {'word/document.xml': _word(body), 'word/footnotes.xml': note, 'word/header1.xml': header},
        {'word/document.xml': [
            ('h1', 'hyperlink', PAGE, True), ('h2', 'hyperlink', OTHER, True), ('img', 'image', SHORT, True),
            ('hd', 'header', 'header1.xml', False), ('fn', 'footnotes', '/word/footnotes.xml', False)],
         'word/footnotes.xml': [('h1', 'hyperlink', SHORT, True)],
         'word/header1.xml': [('h1', 'hyperlink', f'{OTHER}/header', True)]})

    result = read_document_links('a.docx', content)

    assert _urls(result) == [f'{PAGE}#section', OTHER, PAGE, SHORT, f'{OTHER}/header']


def test_a_slide_link_split_by_formatting_is_one_link():
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(4))
    paragraph = box.text_frame.paragraphs[0]
    for text, url in [('the ', PAGE), ('design', PAGE), (' and ', None), ('again', PAGE), ('other', OTHER)]:
        run = paragraph.add_run()
        run.text = text
        if url:
            run.hyperlink.address = url
    next_line = box.text_frame.add_paragraph().add_run()
    next_line.text = 'next paragraph'
    next_line.hyperlink.address = OTHER
    slide.shapes.add_textbox(Inches(1), Inches(5), Inches(2), Inches(1)).click_action.hyperlink.address = SHORT

    result = read_document_links('a.pptx', _saved(deck))

    assert _urls(result) == [PAGE, PAGE, OTHER, OTHER, SHORT]


def test_slide_numbers_follow_the_presentation_order():
    deck = pptx.Presentation()
    for url in (PAGE, OTHER):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.shapes.add_textbox(0, 0, Inches(2), Inches(1)).click_action.hyperlink.address = url
    listed = deck.slides._sldIdLst
    listed.append(listed[0])  # move the first slide behind the second one
    jump = deck.slides[0].shapes.add_textbox(0, 0, Inches(1), Inches(1))
    jump.click_action.target_slide = deck.slides[1]

    result = read_document_links('a.pptx', _saved(deck))

    assert [(link['url'], link['page']) for link in result['links']] == [(OTHER, 1), (PAGE, 2)]


def test_a_link_on_a_word_picture_is_returned_once():
    wp = 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
    a = 'http://schemas.openxmlformats.org/drawingml/2006/main'
    pic = 'http://schemas.openxmlformats.org/drawingml/2006/picture'

    def picture(key):
        # Word writes the click on the drawing and again on the picture inside it
        click = f'<a:hlinkClick xmlns:a="{a}" r:id="{key}"/>'
        return (f'<w:r><w:drawing><wp:inline xmlns:wp="{wp}"><wp:docPr id="1" name="p">{click}</wp:docPr>'
                f'<pic:cNvPr xmlns:pic="{pic}" id="0" name="p">{click}</pic:cNvPr></wp:inline></w:drawing></w:r>')

    # the second picture also sits inside a text hyperlink of the same address
    body = f'<w:p>{picture("h1")}</w:p><w:p><w:hyperlink r:id="h2">{picture("h2")}</w:hyperlink></w:p>'
    content = _package('word/document.xml', {'word/document.xml': _word(body)},
                       {'word/document.xml': [('h1', 'hyperlink', PAGE, True), ('h2', 'hyperlink', OTHER, True)]})

    assert _urls(read_document_links('a.docx', content)) == [PAGE, OTHER]


def test_a_presentation_with_sections_lists_each_slide_once():
    p = 'http://schemas.openxmlformats.org/presentationml/2006/main'
    a = 'http://schemas.openxmlformats.org/drawingml/2006/main'
    p14 = 'http://schemas.microsoft.com/office/powerpoint/2010/main'
    # PowerPoint lists the slides of each section again, by number only
    deck = (f'<p:presentation xmlns:p="{p}" xmlns:r="{R}" xmlns:p14="{p14}">'
            '<p:sldIdLst><p:sldId id="256" r:id="s1"/></p:sldIdLst>'
            '<p:extLst><p:ext><p14:sectionLst><p14:section name="Intro"><p14:sldIdLst><p14:sldId id="256"/>'
            '</p14:sldIdLst></p14:section></p14:sectionLst></p:ext></p:extLst></p:presentation>')
    slide = (f'<p:sld xmlns:p="{p}" xmlns:a="{a}" xmlns:r="{R}"><a:p><a:r>'
             '<a:rPr><a:hlinkClick r:id="h1"/></a:rPr><a:t>design</a:t></a:r></a:p></p:sld>')
    content = _package('ppt/presentation.xml', {'ppt/presentation.xml': deck, 'ppt/slides/slide1.xml': slide}, {
        'ppt/presentation.xml': [('s1', 'slide', 'slides/slide1.xml', False)],
        'ppt/slides/slide1.xml': [('h1', 'hyperlink', PAGE, True)],
    })

    result = read_document_links('a.pptx', content)

    assert result == {'links': [{'url': PAGE, 'page': 1, 'sheet': None, 'kind': 'hyperlink'}],
                      'truncated': False, 'error': None}


def test_excel_formulas_with_a_fixed_address_are_returned():
    def cell(ref, formula):
        return f'<c r="{ref}"><f>{formula}</f></c>'

    rows = ''.join([
        '<row r="1">', cell('A1', f'HYPERLINK("{PAGE}","Design")'),
        cell('B1', f'IF(C1="",hyperlink( "{OTHER}?q=""a""" ),HYPERLINK("{SHORT}"))'), '</row>',
        '<row r="2">', cell('A2', 'HYPERLINK("https://example.com/"&amp;C1,"built")'),
        cell('B2', 'HYPERLINK(C1)'), cell('C2', f'MYHYPERLINK("{OTHER}/no")'), '</row>',
        '<row r="3"><c r="A3"><f t="shared" si="0" ref="A3:A4">',
        'HYPERLINK("https://example.com/shared",B3)</f></c></row>',
        '<row r="4"><c r="A4"><f t="shared" si="0"/></c></row>',
        # a sheet may leave out the references of rows and cells
        f'<row><c><f>HYPERLINK("{OTHER}/unnumbered")</f></c></row>'])

    result = read_document_links('a.xlsx', _workbook(_sheet(rows)))

    assert _urls(result) == [PAGE, f'{OTHER}?q="a"', SHORT, 'https://example.com/shared',
                             'https://example.com/shared', f'{OTHER}/unnumbered']
    assert {(link['kind'], link['sheet']) for link in result['links']} == {('formula', 'Data')}


def test_excel_links_follow_the_cell_order_and_one_cell_gives_one_link():
    rows = (f'<row r="1"><c r="B1"><f>HYPERLINK("{OTHER}")</f></c></row>'
            f'<row r="2"><c r="A2"><f>HYPERLINK("{PAGE}")</f></c></row>')
    hyperlinks = ('<hyperlink ref="A2" r:id="h1"/><hyperlink ref="A1:C1" r:id="h1" location="Sheet!A1"/>'
                  '<hyperlink ref="D1" location="Data!A1"/>')
    content = _workbook(_sheet(rows, hyperlinks), [('h1', 'hyperlink', PAGE, True)])

    result = read_document_links('a.xlsx', content)

    assert [(link['url'], link['kind']) for link in result['links']] == [
        (f'{PAGE}#Sheet!A1', 'hyperlink'), (OTHER, 'formula'), (PAGE, 'hyperlink')]


def test_excel_sheets_are_read_in_workbook_order():
    book = openpyxl.Workbook()
    book.active.title = 'Second'
    book.active['A1'].hyperlink = OTHER
    book.create_sheet('Первый', 0)['A1'].hyperlink = PAGE

    result = read_document_links('a.xlsx', _saved(book))

    assert [(link['url'], link['sheet']) for link in result['links']] == [(PAGE, 'Первый'), (OTHER, 'Second')]


@pytest.mark.parametrize('name', ['old.xls', 'notes.txt', 'picture.png', 'no_extension', ''])
def test_other_file_types_are_unsupported(name):
    result = read_document_links(name, b'anything')

    assert result == {'links': [], 'truncated': False, 'error': 'unsupported'}


@pytest.mark.parametrize('extension', TYPES)
@pytest.mark.parametrize('content', [b'', b'not a document', b'PK\x03\x04' + b'\x00' * 40])
def test_a_damaged_file_is_corrupt(extension, content):
    result = read_document_links(f'a.{extension}', content)

    assert result == {'links': [], 'truncated': False, 'error': 'corrupt'}


@pytest.mark.parametrize('content', [
    _package('word/document.xml', {}),
    _package('word/document.xml', {'word/document.xml': b'<w:document'}),
    _package('ppt/presentation.xml', {}, {'': []}),
], ids=['main part missing', 'broken xml', 'no main part named'])
def test_an_office_package_with_a_broken_part_is_corrupt(content):
    assert read_document_links('a.docx', content)['error'] == 'corrupt'


def test_an_external_entity_is_never_read(tmp_path):
    secret = tmp_path / 'local.txt'
    secret.write_text(f'{OTHER}/from-the-disk')
    document = (f'<?xml version="1.0"?><!DOCTYPE d [<!ENTITY x SYSTEM "{secret.as_uri()}">]>'
                f'<w:document xmlns:w="{W}"><w:fldSimple w:instr="HYPERLINK {PAGE}"/>'
                '<w:instrText>&x;</w:instrText></w:document>')
    content = _package('word/document.xml', {'word/document.xml': document})

    result = read_document_links('a.docx', content)

    assert result == {'links': [], 'truncated': False, 'error': 'corrupt'}


def test_a_password_protected_pdf_is_encrypted():
    with pymupdf.open() as document:
        document.new_page()
        content = document.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw='made-up', owner_pw='owner')

    assert read_document_links('a.pdf', content)['error'] == 'encrypted'


@pytest.mark.parametrize('extension', ['docx', 'pptx', 'xlsx'])
def test_a_password_protected_office_file_is_encrypted(extension):
    compound_file = bytes.fromhex('d0cf11e0a1b11ae1') + b'\x00' * 64 + 'EncryptedPackage'.encode('utf-16-le')

    assert read_document_links(f'a.{extension}', compound_file)['error'] == 'encrypted'


def test_an_encrypted_zip_entry_is_encrypted():
    content = bytearray(_build('docx', [('text', PAGE)]))
    start = content.index(b'PK\x01\x02')
    content[start + 8] |= 0x1  # the encryption bit of the first entry in the central directory

    assert read_document_links('a.docx', bytes(content))['error'] == 'encrypted'


def test_an_entry_with_another_compression_is_corrupt():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_BZIP2) as archive:
        archive.writestr('word/document.xml', _word(''))

    assert read_document_links('a.docx', buffer.getvalue())['error'] == 'corrupt'


@pytest.mark.parametrize('extension', TYPES)
def test_a_file_over_the_size_limit_is_too_large(extension, monkeypatch):
    content = _build(extension, [('text', PAGE)])
    monkeypatch.setattr(document_links, 'MAX_FILE_BYTES', len(content))
    at_limit = read_document_links(f'a.{extension}', content)
    over_limit = read_document_links(f'a.{extension}', content + b'\n')

    assert _urls(at_limit) == [PAGE]
    assert over_limit == {'links': [], 'truncated': False, 'error': 'too_large'}


@pytest.mark.parametrize('extension', ['docx', 'pptx', 'xlsx'])
def test_a_package_that_unpacks_over_the_limit_is_too_large(extension, monkeypatch):
    content = _build(extension, [('text', PAGE)])
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        unpacked = sum(entry.file_size for entry in archive.infolist())

    monkeypatch.setattr(document_links, 'MAX_UNPACKED_BYTES', unpacked)
    assert _urls(read_document_links(f'a.{extension}', content)) == [PAGE]
    monkeypatch.setattr(document_links, 'MAX_UNPACKED_BYTES', unpacked - 1)
    assert read_document_links(f'a.{extension}', content)['error'] == 'too_large'


@pytest.mark.parametrize('extension', TYPES)
def test_a_passed_deadline_is_too_slow(extension):
    content = _build(extension, [('text', PAGE)])

    late = read_document_links(f'a.{extension}', content, deadline=time.monotonic() - 1)
    in_time = read_document_links(f'a.{extension}', content, deadline=time.monotonic() + 60)

    assert late == {'links': [], 'truncated': False, 'error': 'too_slow'}
    assert _urls(in_time) == [PAGE]


@pytest.mark.parametrize('extension', TYPES)
def test_a_deadline_stops_a_file_that_is_being_parsed(extension, monkeypatch):
    content = _build(extension, [('text', PAGE)])
    ticks = iter([0.0])  # in time at the start, late at every check inside the file
    monkeypatch.setattr(document_links.time, 'monotonic', lambda: next(ticks, 100.0))

    assert read_document_links(f'a.{extension}', content, deadline=10.0)['error'] == 'too_slow'


def test_an_unexpected_error_is_failed_and_logs_no_file_value(monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise RuntimeError(f'cannot read {PAGE} of secret-plan.pdf')

    monkeypatch.setattr(pymupdf, 'open', broken)

    with caplog.at_level(logging.WARNING, logger=document_links.__name__):
        result = read_document_links('secret-plan.pdf', b'content')

    assert result == {'links': [], 'truncated': False, 'error': 'failed'}
    assert 'RuntimeError' in caplog.text
    assert 'secret-plan' not in caplog.text and PAGE not in caplog.text


@pytest.mark.parametrize('extension', TYPES)
def test_an_address_over_the_length_limit_is_left_out(extension):
    longest = f'{OTHER}/'.ljust(4096, 'a')
    content = _build(extension, [('longest', longest), ('longer', longest + 'a'), ('short', PAGE)])

    assert _urls(read_document_links(f'a.{extension}', content)) == [longest, PAGE]


def test_a_sheet_name_over_the_length_limit_is_cut():
    rows = f'<row r="1"><c r="A1"><f>HYPERLINK("{PAGE}")</f></c></row>'

    at_limit = read_document_links('a.xlsx', _workbook(_sheet(rows), name='ы' * 255))
    over_limit = read_document_links('a.xlsx', _workbook(_sheet(rows), name='ы' * 300))

    assert [link['sheet'] for link in at_limit['links'] + over_limit['links']] == ['ы' * 255] * 2


def test_a_deadline_that_passes_inside_a_pdf_page_stops_the_read(monkeypatch):
    content = _typed_pdf([f'{PAGE} and many other words of one page'])
    ticks = iter([0.0, 0.0])  # in time at the start and at the page, late among its words
    monkeypatch.setattr(document_links.time, 'monotonic', lambda: next(ticks, 100.0))

    result = read_document_links('a.pdf', content, deadline=10.0)

    assert result == {'links': [], 'truncated': False, 'error': 'too_slow'}


TOO_LARGE = {'links': [], 'truncated': False, 'error': 'too_large'}


def _field_mark(kind):
    return f'<w:r><w:fldChar w:fldCharType="{kind}"/></w:r>'


def _field_piece(text):
    return f'<w:r><w:instrText xml:space="preserve">{text}</w:instrText></w:r>'


def _word_file(body):
    return _package('word/document.xml', {'word/document.xml': _word(f'<w:p>{body}</w:p>')})


BEGIN, PIECE = _field_mark('begin'), _field_piece('a')


@pytest.mark.parametrize('within, over', [
    (BEGIN * 3, BEGIN * 4),
    (BEGIN + PIECE * 2, BEGIN + PIECE * 3),
    (BEGIN + PIECE + BEGIN, (BEGIN + PIECE) * 2),
], ids=['open fields', 'pieces of one field', 'pieces of nested fields'])
def test_a_word_file_with_too_many_open_field_parts_is_too_large(within, over, monkeypatch):
    monkeypatch.setattr(document_links, 'MAX_KEPT_ITEMS', 3)

    assert read_document_links('a.docx', _word_file(within))['error'] is None
    assert read_document_links('a.docx', _word_file(over)) == TOO_LARGE


def test_fields_that_are_closed_do_not_count_against_the_limit(monkeypatch):
    monkeypatch.setattr(document_links, 'MAX_KEPT_ITEMS', 3)
    field = BEGIN + _field_piece(f'HYPERLINK {PAGE}') + _field_mark('separate') + _field_mark('end')

    assert _urls(read_document_links('a.docx', _word_file(field * 10))) == [PAGE] * 10


def test_a_part_with_too_many_listed_elements_is_too_large(monkeypatch):
    monkeypatch.setattr(document_links, 'MAX_KEPT_ITEMS', 3)

    def book(count):
        return _workbook(_sheet(''), [(f'h{number}', 'hyperlink', PAGE, True) for number in range(count)])

    assert _urls(read_document_links('a.xlsx', book(3))) == []
    assert read_document_links('a.xlsx', book(4)) == TOO_LARGE


def test_a_sheet_with_too_many_shared_formulas_is_too_large(monkeypatch):
    monkeypatch.setattr(document_links, 'MAX_KEPT_ITEMS', 3)

    def book(numbers):
        cells = ''.join(f'<c><f t="shared" si="{number}">HYPERLINK("{PAGE}")</f></c>' for number in numbers)
        return _workbook(_sheet(f'<row r="1">{cells}</row>'))

    assert len(_urls(read_document_links('a.xlsx', book([0, 1, 2, 2])))) == 4
    assert read_document_links('a.xlsx', book([0, 1, 2, 3])) == TOO_LARGE


def _shared_book(addresses, cells=()) -> bytes:
    """One cell holds the formula with all the addresses; the other cells only refer to it."""
    formula = '&amp;'.join(f'HYPERLINK("{address}")' for address in addresses)
    master = f'<c r="A1"><f t="shared" si="0">{formula}</f></c>'
    return _workbook(_sheet(f'<row r="1">{master}{"".join(cells)}</row>'))


def _count_calls(monkeypatch, owner, name) -> list:
    calls = []
    original = getattr(owner, name)

    def counted(*args):
        calls.append(None)
        return original(*args)

    monkeypatch.setattr(owner, name, counted)
    return calls


@pytest.mark.parametrize('addresses, reference', [
    pytest.param([PAGE] * 50, '', id='repeated addresses'),
    pytest.param([f'{PAGE}/{number}' for number in range(4)], ' r="A1"', id='one cell repeated'),
])
def test_shared_formula_addresses_are_not_checked_again_for_each_cell(addresses, reference, monkeypatch):
    monkeypatch.setattr(document_links, 'MAX_LINKS_PER_FILE', 5)
    content = _shared_book(addresses, [f'<c{reference}><f t="shared" si="0"/></c>'] * 50)
    calls = _count_calls(monkeypatch, document_links, '_is_web')

    result = read_document_links('a.xlsx', content)

    assert set(_urls(result)) == set(addresses)
    assert len(calls) <= len(addresses) + 50


def test_shared_formula_addresses_are_not_walked_when_the_link_limit_is_full(monkeypatch):
    monkeypatch.setattr(document_links, 'MAX_LINKS_PER_FILE', 5)
    content = _shared_book([f'{PAGE}/{number}' for number in range(50)], ['<c><f t="shared" si="0"/></c>'] * 50)
    calls = _count_calls(monkeypatch, document_links._Sheet, '_keep')

    result = read_document_links('a.xlsx', content)

    assert (len(_urls(result)), result['truncated']) == (5, True)
    assert len(calls) <= 6


def test_a_shared_formula_over_the_link_limit_is_cut_and_reported():
    addresses = [f'{PAGE}/{number}' for number in range(document_links.MAX_LINKS_PER_FILE + 100)]

    result = read_document_links('a.xlsx', _shared_book(addresses))

    assert _urls(result) == addresses[:document_links.MAX_LINKS_PER_FILE]
    assert result['truncated'] is True


def test_repeats_and_other_schemes_of_a_shared_formula_take_no_place_of_a_link(monkeypatch):
    monkeypatch.setattr(document_links, 'MAX_LINKS_PER_FILE', 2)
    addresses = [f'mailto:{number}@example.com' for number in range(5)] + [PAGE] + [f' {PAGE} '] * 5 + [OTHER]

    result = read_document_links('a.xlsx', _shared_book(addresses))

    assert _urls(result) == [PAGE, OTHER]
    assert result['truncated'] is False
