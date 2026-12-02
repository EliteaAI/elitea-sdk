"""A synthetic, scrubbed copy of the policy portal: the Graph answers a profile run reads.

The structure follows the portal (a landing page `Areas`, area pages, sub-area pages and headings
above the document links). Page and file names are invented except the two country-version files of
the portal examples. A recording of the real answers replaces these constants without changing the
tests: the hosts come from the profile registry, never from this file.
"""
from elitea_sdk.tools.sharepoint.graph_wrapper import SharepointGraphWrapper
from elitea_sdk.tools.sharepoint.site_profiles import EPAM_POLICY
from tests.tools.sharepoint.helpers import Backend

SITE = EPAM_POLICY.site_url
PAGE_BASE = f"{SITE}/SitePages"
LIBRARY_BASE = f"{SITE}/Shared%20Documents"

# library files: (folder below the library root or "", name, drive item id)
FILES = (
    ("Finance", "Intro.pdf", "d-intro"),
    ("Finance", "Travel-Policy.pdf", "d-travel"),
    ("People", "Hiring-Guide.pdf", "d-guide"),
    ("People", "EPAM_BackgroundCheckScreening.pdf", "d-screening"),
    ("People", "EPAM_BackgroundCheckScreening-IN.pdf", "d-screening-in"),
    ("Security", "Security-IT.pdf", "d-security-it"),
    ("", "Loose.pdf", "d-loose"),
)


def file_url(folder, name):
    return f"{LIBRARY_BASE}/{folder + '/' if folder else ''}{name}"


def link(folder, name):
    return f'<a href="{file_url(folder, name)}">{name}</a>'


def page_link(name):
    return f'<a href="{PAGE_BASE}/{name}">{name[:-5]}</a>'


# page file name -> (page id, text web part html)
PAGES = {
    "Areas.aspx": ("p-areas", page_link("Finance.aspx") + page_link("People.aspx")),
    "Finance.aspx": ("p-finance", link("Finance", "Intro.pdf")
                     + "<h2>Travel</h2>" + link("Finance", "Travel-Policy.pdf")
                     + "<h2>Expenses</h2>" + link("Finance", "Travel-Policy.pdf")),
    "People.aspx": ("p-people", page_link("Hiring.aspx")
                    + "<h3>Screening</h3>" + link("People", "EPAM_BackgroundCheckScreening-IN.pdf")),
    "Hiring.aspx": ("p-hiring", link("People", "Hiring-Guide.pdf") + link("People", "EPAM_BackgroundCheckScreening.pdf")),
    "Welcome.aspx": ("p-welcome", "<p>Welcome</p>"),
}


def drive_item(folder, name, item_id):
    return {"id": item_id, "name": name, "webUrl": file_url(folder, name), "createdDateTime": "c",
            "lastModifiedDateTime": "2026-01-01", "file": {},
            "parentReference": {"path": f"/drives/d/root:{'/' + folder if folder else ''}"}}


def listed_portal_file(folder, name, item_id):
    item = drive_item(folder, name, item_id)
    return {"Name": name, "Path": f"{item['parentReference']['path']}/{name}", "Created": "c",
            "Modified": "2026-01-01", "Link": item["webUrl"], "id": item_id}


class PortalBackend(Backend, SharepointGraphWrapper):
    """The delegated Graph backend of the portal, with its network calls replaced."""

    def __init__(self, pages=None, files=FILES):
        super().__init__([listed_portal_file(*entry) for entry in files])
        self.pages = dict(PAGES if pages is None else pages)
        self.linked = {file_url(folder, name): drive_item(folder, name, item_id) for folder, name, item_id in files}
        self.unreadable = set()
        self.list_fails = False
        self.page_requests = []

    def library_list_client(self):
        return self

    def site_id(self):
        return "site-1"

    def get_json(self, url, params=None):
        self.page_requests.append(url)
        if url.endswith("/pages/microsoft.graph.sitePage"):
            if self.list_fails:
                raise RuntimeError("the page list failed")
            return {"value": [{"id": page_id, "name": name, "title": name[:-5], "webUrl": f"{PAGE_BASE}/{name}",
                               "lastModifiedDateTime": "2026-01-01"} for name, (page_id, _) in self.pages.items()]}
        name, (page_id, html) = next((name, entry) for name, entry in self.pages.items()
                                     if f"/pages/{entry[0]}/" in url)
        if name in self.unreadable:
            raise RuntimeError("the page could not be read")
        return {"canvasLayout": {"horizontalSections": [{"columns": [{"webparts": [{"innerHtml": html}]}]}]}}

    def find_linked_file(self, url):
        return self.linked.get(url)

    def get_sharepoint_token(self):
        return "sp-token"
