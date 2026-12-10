"""The portal profile registry and the area reader: nothing here needs a toolkit."""
import json
import logging
import re
from datetime import datetime, timezone
from urllib.parse import quote

import pytest

from elitea_sdk.tools.sharepoint import site_profiles
from elitea_sdk.tools.sharepoint.library_metadata import LibraryEntry, LibraryIndex
from elitea_sdk.tools.sharepoint.site_pages import (
    LinkedDocument,
    SitePage,
    SitePagesResult,
    SitePagesSettingError,
    read_settings,
    walk_site_pages,
)
from elitea_sdk.tools.sharepoint.site_profiles import (
    EPAM_POLICY,
    MAX_TREE_AREAS,
    MAX_TREE_SUB_AREAS,
    REASON_LANDING_NOT_LISTED,
    REASON_LANDING_NOT_READ,
    REASON_NO_AREA_LINKS,
    REASON_NO_DOCUMENT_TAGGED,
    REASON_PAGE_LIST_EMPTY,
    REASON_STRUCTURE_UNREADABLE,
    STATE_FALLBACK,
    STATE_OFF,
    STATE_OK,
    STATE_PARTIAL,
    TAG_KEY,
    UNASSIGNED,
    ProfileRead,
    _read_html,
    Tally,
    build_tree,
    choose_landing_page,
    classify,
    country_version_of,
    document_type_of,
    file_keys,
    match_profile,
    portal_site_url,
    read_site_profile,
    tag_values,
)
from tests.tools.sharepoint.portal_recording import (
    PAGE_BASE,
    PAGES,
    SITE,
    PortalBackend,
    file_url,
    link,
    page_link,
)


def walked(backend=None):
    backend = backend or PortalBackend()
    return walk_site_pages(lambda: backend, SITE, backend.find_linked_file, read_settings(SITE))


def pages_with(**changes):
    pages = dict(PAGES)
    pages.update(changes)
    return pages


BUILT_AT = "2026-01-02T03:04:05.000000+00:00"


def portal_tree(result):
    """The tree of a walk, with every linked document counted as a listed file."""
    read = classify(EPAM_POLICY, result)
    tally = Tally()
    for item_id, pairs in read.file_pairs.items():
        tally.add(item_id, pairs)
    return build_tree(EPAM_POLICY, read.state, read=read, tally=tally, built_at=BUILT_AT)


def descriptions_of(tree):
    """The descriptions of a tree: by area name, and by (area, sub-area)."""
    areas = {area["name"]: area["description"] for area in tree["areas"] if "description" in area}
    sub_areas = {(area["name"], sub["name"]): sub["description"] for area in tree["areas"]
                 for sub in area["sub_areas"] if "description" in sub}
    return areas, sub_areas


def finance_tree(html):
    return portal_tree(walked(PortalBackend(pages_with(**{"Finance.aspx": ("p-finance", html)}))))


class TestMatchProfile:
    @pytest.mark.parametrize("url", [
        "https://epam.sharepoint.com/sites/policy",
        "https://epam.sharepoint.com/sites/policy/",
        "https://EPAM.SharePoint.com/Sites/Policy",
        "  https://epam.sharepoint.com/sites/policy  ",
        "https://epam.sharepoint.com:443/sites/policy",
    ])
    def test_the_portal_url_matches_with_any_case_and_a_final_slash(self, url):
        assert match_profile(url) is EPAM_POLICY

    @pytest.mark.parametrize("url", [
        "https://epam.sharepoint.com/sites/policy2",
        "https://epam.sharepoint.com/sites/policy/sub",
        "https://epam.sharepoint.com/sites/policy/SitePages/Home.aspx",
        "https://epam.sharepoint.com/sites/other",
        "https://epam.sharepoint.com",
        "https://epam.sharepoint.com/sites/policy//",
        "https://xepam.sharepoint.com/sites/policy",
        "https://epam.sharepoint.com.evil.io/sites/policy",
        "https://evil.io/epam.sharepoint.com/sites/policy",
        "https://policy.epam.com.evil.io/sites/policy",
        "http://epam.sharepoint.com/sites/policy",
        "https://epam.sharepoint.com:8443/sites/policy",
        "https://user@epam.sharepoint.com/sites/policy",
        "https://epam.sharepoint.com/sites/policy?x=1",
        "https://epam.sharepoint.com/sites/policy#top",
        "https://epam.sharepoint.com/sites/policy\x00",
        # the long s casefolds to s, so a casefold compare would match this other URL
        "https://epam.sharepoint.com/ſites/policy",
        # a letter whose lower case is longer than itself
        "https://epam.sharepoint.com/sites/polİcy",
        "https://epam.sharepoint.com/sites/полиси",
        "",
        "not a url",
    ])
    def test_another_url_never_matches(self, url):
        assert match_profile(url) is None

    @pytest.mark.parametrize("value", [None, 5, True, ["https://epam.sharepoint.com/sites/policy"], b"x"])
    def test_a_value_that_is_not_text_never_matches(self, value):
        assert match_profile(value) is None


class TestPortalSiteUrl:
    @pytest.mark.parametrize("url", [
        "https://policy.epam.com", "https://policy.epam.com/", "https://POLICY.epam.com",
        "  https://policy.epam.com  ", "https://policy.epam.com:443",
    ])
    def test_the_short_host_with_no_path_gives_the_site_url(self, url):
        assert portal_site_url(url) == "https://epam.sharepoint.com/sites/policy"
        assert match_profile(portal_site_url(url)) is EPAM_POLICY

    @pytest.mark.parametrize("url", [
        "https://policy.epam.com/sites/policy",
        "https://policy.epam.com/?a=1",
        "https://policy.epam.com#top",
        "https://policy.epam.com:8443",
        "https://user@policy.epam.com",
        "http://policy.epam.com",
        "https://policy.epam.com.evil.io",
        "https://sub.policy.epam.com",
        "https://xpolicy.epam.com",
        "policy.epam.com",
        "https://epam.sharepoint.com/sites/policy",
        "https://contoso.sharepoint.com/sites/team",
        "",
    ])
    def test_every_other_url_stays_unchanged(self, url):
        assert portal_site_url(url) == url

    @pytest.mark.parametrize("value", [None, 5, ["https://policy.epam.com"]])
    def test_a_value_that_is_not_text_stays_unchanged(self, value):
        assert portal_site_url(value) is value


class TestReadSiteProfile:
    @pytest.mark.parametrize("value, expected", [(None, "auto"), ("auto", "auto"), ("off", "off"),
                                                 ("", "auto"), ("  ", "auto"), ("\n\t", "auto")])
    def test_a_known_or_blank_value_is_read(self, value, expected):
        assert read_site_profile(value) == expected

    @pytest.mark.parametrize("value", ["on", "AUTO", " off", "Off", 1, 0, True, False, ["off"], {"off": 1}])
    def test_any_other_value_raises_a_setting_error(self, value):
        with pytest.raises(SitePagesSettingError) as raised:
            read_site_profile(value)
        assert raised.value.status_code == 400
        assert raised.value.body == {"error": str(raised.value)}


class TestChooseLandingPage:
    def listed(self, title, file_name="Other.aspx"):
        return SitePage(page_id=f"id-{title}", title=title, url=f"{PAGE_BASE}/{file_name}",
                        path=f"/sites/policy/SitePages/{file_name}")

    def test_the_landing_page_is_found_by_its_title(self):
        landing = self.listed("AREAS")
        assert choose_landing_page(EPAM_POLICY, [self.listed("Home"), landing]) is landing

    def test_the_landing_page_is_found_by_its_file_name_when_the_title_differs(self):
        landing = self.listed("All policy areas", "areas.ASPX")
        assert choose_landing_page(EPAM_POLICY, [landing]) is landing

    def test_no_landing_page_gives_none(self):
        assert choose_landing_page(EPAM_POLICY, [self.listed("Welcome"), self.listed("Areas of work")]) is None
        assert choose_landing_page(EPAM_POLICY, []) is None

    def test_the_home_page_is_the_landing_page_when_the_site_has_no_areas_page(self):
        home = self.listed("home", "Home.aspx")
        assert choose_landing_page(EPAM_POLICY, [self.listed("Welcome"), home]) is home
        by_file = self.listed("Start here", "HOME.aspx")
        assert choose_landing_page(EPAM_POLICY, [by_file]) is by_file

    def test_the_areas_page_wins_over_the_home_page_in_any_order(self):
        home, landing = self.listed("Home", "Home.aspx"), self.listed("Areas")
        assert choose_landing_page(EPAM_POLICY, [home, landing]) is landing
        assert choose_landing_page(EPAM_POLICY, [landing, home]) is landing


HOME_PAGE_ID = "p-home"


def home_page(*blocks):
    """The html of a Home page: each block is a heading and the links under it."""
    return "".join(f"<h2>{heading}</h2>{body}" for heading, body in blocks)


def home_pages(areas_block, **changes):
    """The portal with no Areas page: the Home page lists the areas in its Areas block."""
    pages = {name: entry for name, entry in PAGES.items() if name != "Areas.aspx"}
    pages["Delivery.aspx"] = ("p-delivery", link("Security", "Security-IT.pdf"))
    pages["Home.aspx"] = (HOME_PAGE_ID, home_page(
        ("Areas", areas_block), ("Service Delivery", page_link("Delivery.aspx") + page_link("Welcome.aspx"))))
    pages.update(changes)
    return pages


class TestHomePageLanding:
    AREAS_BLOCK = page_link("Finance.aspx") + page_link("People.aspx")

    def test_the_areas_are_the_pages_of_the_areas_block_of_the_home_page(self):
        read = classify(EPAM_POLICY, walked(PortalBackend(home_pages(self.AREAS_BLOCK))))

        assert read.state == STATE_OK and read.reason == "" and read.warnings == []
        assert read.area_names == {"Finance", "People"}
        assert read.file_tags("d-guide")["area"] == "People"
        assert read.file_tags("d-guide")["sub_area"] == "Hiring"

    def test_a_page_linked_from_the_service_delivery_block_is_no_area(self):
        read = classify(EPAM_POLICY, walked(PortalBackend(home_pages(self.AREAS_BLOCK))))

        assert "Delivery" not in read.area_names and "Welcome" not in read.area_names
        assert read.file_tags("d-security-it") == {"area": UNASSIGNED, "sub_area": UNASSIGNED}

    def test_a_link_above_every_heading_of_the_home_page_is_no_area(self):
        html = page_link("Delivery.aspx") + home_page(("Areas", self.AREAS_BLOCK))
        pages = home_pages(self.AREAS_BLOCK, **{"Home.aspx": (HOME_PAGE_ID, html)})

        read = classify(EPAM_POLICY, walked(PortalBackend(pages)))

        assert read.area_names == {"Finance", "People"}

    def test_the_block_heading_is_found_without_case_and_its_links_without_path_case(self):
        block = ('<a href="/sites/policy/sitepages/FINANCE.ASPX">x</a>'
                 '<a href="/sites/policy/SitePages/Gone.aspx">not on the site</a>')
        html = home_page(("  areas ", block))

        read = classify(EPAM_POLICY, walked(PortalBackend(home_pages(block, **{"Home.aspx": (HOME_PAGE_ID, html)}))))

        assert read.area_names == {"Finance"}

    @pytest.mark.parametrize("tag", ["h3", "h4"])
    def test_the_areas_block_is_found_under_a_deeper_heading(self, tag):
        html = (f"<{tag}>Areas</{tag}>{self.AREAS_BLOCK}"
                f"<{tag}>Service Delivery</{tag}>{page_link('Delivery.aspx')}")

        read = classify(EPAM_POLICY, walked(PortalBackend(home_pages("", **{"Home.aspx": (HOME_PAGE_ID, html)}))))

        assert read.state == STATE_OK and read.area_names == {"Finance", "People"}

    def test_a_document_under_two_sub_areas_is_in_both_places_of_the_tree(self):
        tree = portal_tree(walked(PortalBackend(home_pages(self.AREAS_BLOCK))))

        finance = next(area for area in tree["areas"] if area["name"] == "Finance")
        places = {sub["name"]: sub["items"] for sub in finance["sub_areas"]}
        assert tree["state"] == STATE_OK
        assert [area["name"] for area in tree["areas"]] == ["Finance", "People"]
        assert "d-travel" in places["Travel"] and "d-travel" in places["Expenses"]

    def test_the_areas_page_is_the_first_choice_when_the_site_has_both(self):
        pages = home_pages(page_link("Delivery.aspx"), **{"Areas.aspx": PAGES["Areas.aspx"]})

        read = classify(EPAM_POLICY, walked(PortalBackend(pages)))

        assert read.area_names == {"Finance", "People"}

    def test_a_home_page_with_no_areas_block_is_a_fallback_that_warns(self):
        html = home_page(("Service Delivery", page_link("Finance.aspx") + page_link("People.aspx")))
        pages = home_pages("", **{"Home.aspx": (HOME_PAGE_ID, html)})

        read = classify(EPAM_POLICY, walked(PortalBackend(pages)))

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_NO_AREA_LINKS)
        assert not read.tags_areas

    def test_an_areas_block_with_no_page_link_is_a_fallback_that_warns(self):
        pages = home_pages(link("Finance", "Intro.pdf") + "<p>None yet</p>")

        read = classify(EPAM_POLICY, walked(PortalBackend(pages)))

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_NO_AREA_LINKS)

    def test_a_home_page_that_cannot_be_read_is_a_fallback_that_warns(self):
        backend = PortalBackend(home_pages(self.AREAS_BLOCK))
        backend.unreadable = {"Home.aspx"}

        read = classify(EPAM_POLICY, walked(backend))

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_LANDING_NOT_READ)

    def test_a_site_with_neither_an_areas_page_nor_a_home_page_is_a_fallback_that_warns(self):
        pages = {name: entry for name, entry in PAGES.items() if name != "Areas.aspx"}

        read = classify(EPAM_POLICY, walked(PortalBackend(pages)))

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_LANDING_NOT_LISTED)

    def test_the_home_page_links_are_not_read_from_another_site(self):
        other = '<a href="https://other.sharepoint.com/sites/policy/SitePages/Finance.aspx">Finance</a>'

        read = classify(EPAM_POLICY, walked(PortalBackend(home_pages(other))))

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_NO_AREA_LINKS)


class TestAreaStructure:
    def test_every_document_linked_from_an_area_page_gets_its_area_and_sub_area(self):
        read = classify(EPAM_POLICY, walked())

        assert read.state == STATE_OK and read.reason == "" and read.warnings == []
        assert read.area_names == {"Finance", "People"}
        assert read.file_tags("d-intro") == {
            "area": "Finance", "sub_area": "Finance", "section_path": "Finance / Finance", "section": "Finance"}
        assert read.file_tags("d-guide")["sub_area"] == "Hiring"
        assert read.file_tags("d-guide")["area"] == "People"
        assert read.file_tags("d-screening-in")["sub_area"] == "Screening"

    def test_a_document_linked_under_two_headings_has_both_sub_areas(self):
        tags = classify(EPAM_POLICY, walked()).file_tags("d-travel")

        assert tags == {"area": "Finance", "sub_area": "Expenses; Travel",
                        "section_path": "Finance / Expenses; Finance / Travel", "section": "Expenses; Travel"}

    def test_a_document_linked_from_an_area_page_and_a_sub_area_page_has_every_pair(self):
        screening = link("People", "EPAM_BackgroundCheckScreening.pdf")
        pages = pages_with(**{"People.aspx": ("p-people", page_link("Hiring.aspx") + "<h3>Screening</h3>" + screening)})

        tags = classify(EPAM_POLICY, walked(PortalBackend(pages))).file_tags("d-screening")

        assert tags["area"] == "People"
        assert tags["sub_area"] == "Hiring; Screening"

    def test_a_document_linked_from_two_areas_has_both_areas(self):
        shared = link("Finance", "Intro.pdf")
        pages = pages_with(**{"People.aspx": ("p-people", page_link("Hiring.aspx") + shared)})

        tags = classify(EPAM_POLICY, walked(PortalBackend(pages))).file_tags("d-intro")

        assert tags["area"] == "Finance; People"
        assert tags["section_path"] == "Finance / Finance; People / People"

    def test_a_link_under_no_heading_takes_the_area_name_and_a_link_above_a_heading_does_not_take_it(self):
        read = classify(EPAM_POLICY, walked())

        assert read.file_tags("d-intro")["sub_area"] == "Finance"
        assert "Travel" not in read.file_tags("d-intro")["sub_area"]

    def test_an_empty_heading_takes_the_area_name_and_a_non_ascii_heading_is_kept(self):
        html = (link("Finance", "Intro.pdf") + "<h2>   </h2>" + link("Finance", "Travel-Policy.pdf")
                + "<h2>Prévention — 日本</h2>" + link("People", "Hiring-Guide.pdf"))
        pages = pages_with(**{"Finance.aspx": ("p-finance", html)})

        read = classify(EPAM_POLICY, walked(PortalBackend(pages)))

        assert read.file_tags("d-travel")["sub_area"] == "Finance"
        assert read.file_tags("d-guide")["sub_area"] == "Hiring; Prévention — 日本"

    def test_a_document_no_area_page_links_is_unassigned(self):
        read = classify(EPAM_POLICY, walked())

        assert read.file_tags("d-security-it") == {"area": UNASSIGNED, "sub_area": UNASSIGNED}
        assert read.file_tags(None) == {"area": UNASSIGNED, "sub_area": UNASSIGNED}

    def test_the_page_tags_follow_the_page_kind(self):
        read = classify(EPAM_POLICY, walked())

        assert read.page_tags("p-finance")["area"] == "Finance"
        assert read.page_tags("p-finance")["sub_area"] == "Finance"
        assert read.page_tags("p-hiring")["area"] == "People"
        assert read.page_tags("p-hiring")["sub_area"] == "Hiring"
        for page_id in ("p-areas", "p-welcome", "p-unknown"):
            assert read.page_tags(page_id) == {"area": UNASSIGNED, "sub_area": UNASSIGNED}

    def test_the_read_sends_no_request(self):
        backend = PortalBackend()
        result = walked(backend)
        requests_after_walk = list(backend.page_requests)

        classify(EPAM_POLICY, result)

        assert backend.page_requests == requests_after_walk

    def test_tag_values_are_sorted_and_joined_for_any_order(self):
        assert tag_values([("B", "y"), ("A", "x"), ("A", "x")]) == {
            "area": "A; B", "sub_area": "x; y", "section_path": "A / x; B / y", "section": "x; y"}


class TestFallbacks:
    def test_a_page_list_that_fails_is_a_fallback_with_no_warning_of_its_own(self):
        backend = PortalBackend()
        backend.list_fails = True

        read = classify(EPAM_POLICY, walked(backend))

        assert (read.state, read.reason, read.warnings) == (STATE_FALLBACK, REASON_PAGE_LIST_EMPTY, [])
        assert not read.tags_areas

    def test_a_site_with_no_pages_is_the_same_fallback(self):
        read = classify(EPAM_POLICY, SitePagesResult())

        assert (read.state, read.reason, read.warnings) == (STATE_FALLBACK, REASON_PAGE_LIST_EMPTY, [])

    def test_a_site_without_the_landing_page_is_a_fallback_that_warns(self):
        pages = {name: entry for name, entry in PAGES.items() if name != "Areas.aspx"}

        read = classify(EPAM_POLICY, walked(PortalBackend(pages)))

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_LANDING_NOT_LISTED)
        assert read.warnings == [
            "The portal profile was not used: the Areas page, the Areas block of the Home page and the area "
            "pages of the portal are not on the site"]

    def test_a_landing_page_that_cannot_be_read_is_a_fallback_that_warns(self):
        backend = PortalBackend()
        backend.unreadable = {"Areas.aspx"}

        read = classify(EPAM_POLICY, walked(backend))

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_LANDING_NOT_READ)
        assert read.warnings == ["The portal profile was not used: the Areas page or the Home page could not be read"]

    def test_a_landing_page_with_no_page_links_is_a_fallback_that_warns(self):
        pages = pages_with(**{"Areas.aspx": ("p-areas", "<p>Nothing here</p>")})

        read = classify(EPAM_POLICY, walked(PortalBackend(pages)))

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_NO_AREA_LINKS)
        assert read.warnings == [
            "The portal profile was not used: the Areas page or the Areas block of the Home page "
            "links to no site page"]

    def test_area_pages_that_link_no_document_are_a_fallback_that_warns(self):
        pages = pages_with(**{"Finance.aspx": ("p-finance", "<p>Empty</p>"),
                              "People.aspx": ("p-people", "<p>Empty</p>")})

        read = classify(EPAM_POLICY, walked(PortalBackend(pages)))

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_NO_DOCUMENT_TAGGED)
        assert read.warnings == [
            "The portal profile was not used: the expected page elements are missing, "
            "no document is linked from an area page and no document names an area in the area column"]

    def test_an_error_while_reading_the_structure_is_a_fallback_and_the_log_holds_no_value(self, caplog):
        result = SitePagesResult(listed_pages=[object()])

        with caplog.at_level(logging.WARNING):
            read = classify(EPAM_POLICY, result)

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_STRUCTURE_UNREADABLE)
        assert read.warnings == ["The portal profile was not used: the portal structure could not be read"]
        messages = [(record.getMessage(), record.args) for record in caplog.records]
        assert messages == [("[SP-profile] the portal structure could not be read: AttributeError",
                             ("AttributeError",))]


class TestPartialStructure:
    def test_an_area_page_that_cannot_be_read_leaves_its_documents_unassigned_and_warns(self):
        backend = PortalBackend()
        backend.unreadable = {"People.aspx"}

        read = classify(EPAM_POLICY, walked(backend))

        assert read.state == STATE_PARTIAL and read.tags_areas
        assert read.warnings == ["The portal profile could not read 1 area page(s): People. "
                                 "Their documents are Unassigned"]
        assert read.file_tags("d-travel")["area"] == "Finance"
        assert read.file_tags("d-guide") == {"area": UNASSIGNED, "sub_area": UNASSIGNED}
        assert read.page_tags("p-people") == {"area": UNASSIGNED, "sub_area": UNASSIGNED}

    def test_a_long_list_of_unread_pages_shows_five_titles_and_the_rest_as_a_count(self):
        def page(name, linked=()):
            return SitePage(page_id=f"id-{name}", title=name, url=f"{PAGE_BASE}/{name}.aspx",
                            path=f"/sites/policy/SitePages/{name}.aspx", linked_from={url: None for url in linked})

        landing = page("Areas")
        landing.html = ""
        areas = [page(f"Area{number}", [landing.url]) for number in range(7)]
        areas[0].html = link("Finance", "Intro.pdf")
        document = LinkedDocument({"id": "d-intro"}, {areas[0].url: None})
        result = SitePagesResult(pages=[landing, areas[0]], listed_pages=[landing, *areas],
                                 documents={"d-intro": document},
                                 link_items={file_url("Finance", "Intro.pdf"): "d-intro"})

        read = classify(EPAM_POLICY, result)

        assert read.state == STATE_PARTIAL
        assert read.warnings == ["The portal profile could not read 6 area page(s): Area1, Area2, Area3, Area4, "
                                 "Area5 and 1 more. Their documents are Unassigned"]


    @pytest.mark.parametrize("partial_name", ["Areas", "Finance", "Hiring"])
    def test_a_structure_page_whose_links_were_not_all_followed_makes_the_run_partial(self, partial_name):
        result = walked()
        urls = {page.title: page.url for page in result.listed_pages}
        result.partial_pages.add(urls[partial_name])

        read = classify(EPAM_POLICY, result)

        assert read.state == STATE_PARTIAL and read.tags_areas
        assert read.warnings == [f"The portal profile could not follow every link of 1 portal page(s): "
                                 f"{partial_name}. Some documents may be Unassigned"]

    def test_an_unfollowed_page_is_named_beside_a_different_unread_page(self):
        backend = PortalBackend()
        backend.unreadable = {"People.aspx"}
        result = walked(backend)
        result.partial_pages.add(next(page.url for page in result.listed_pages if page.title == "Finance"))

        read = classify(EPAM_POLICY, result)

        assert read.state == STATE_PARTIAL
        assert read.warnings == [
            "The portal profile could not read 1 area page(s): People. Their documents are Unassigned",
            "The portal profile could not follow every link of 1 portal page(s): Finance. "
            "Some documents may be Unassigned"]

    def test_a_page_outside_the_structure_in_partial_pages_leaves_the_run_ok(self):
        result = walked()
        result.partial_pages.add(next(page.url for page in result.listed_pages if page.title == "Welcome"))

        read = classify(EPAM_POLICY, result)

        assert read.state == STATE_OK and read.warnings == []

    def test_a_clean_walk_is_ok(self):
        assert classify(EPAM_POLICY, walked()).state == STATE_OK


class TestDescriptions:
    def test_an_area_page_a_sub_area_page_and_a_heading_each_give_a_description(self):
        pages = pages_with(**{
            "Finance.aspx": ("p-finance", "<p>Money <strong>rules</strong>.</p>" + link("Finance", "Intro.pdf")
                             + "<h2>Travel</h2><p>Trips abroad.</p>" + link("Finance", "Travel-Policy.pdf")
                             + "<p>Ask first.</p><h2>Expenses</h2>" + link("Finance", "Travel-Policy.pdf")),
            "Hiring.aspx": ("p-hiring", "<div>How we hire.</div>" + link("People", "Hiring-Guide.pdf")
                            + "<h2>Later</h2><p>Not the introduction.</p>"),
        })

        areas, sub_areas = descriptions_of(portal_tree(walked(PortalBackend(pages))))

        assert areas == {"Finance": "Money rules."}
        assert sub_areas == {("Finance", "Travel"): "Trips abroad. Ask first.", ("People", "Hiring"): "How we hire."}

    def test_a_sub_area_named_like_its_area_does_not_get_the_area_description(self):
        tree = finance_tree("<p>About money.</p>" + link("Finance", "Intro.pdf"))

        assert [sub["name"] for sub in tree["areas"][0]["sub_areas"]] == ["Finance"]
        assert descriptions_of(tree) == ({"Finance": "About money."}, {})

    @pytest.mark.parametrize("intro", [
        "", "   \n\t ", "<p>&nbsp;</p>", "<h1>Finance</h1>", "<script>var a = 1;</script><style>p {}</style>",
    ])
    def test_a_page_with_no_text_before_its_first_heading_gives_no_description(self, intro):
        tree = finance_tree(intro + link("Finance", "Intro.pdf") + "<h2>Travel</h2>"
                            + link("Finance", "Travel-Policy.pdf"))

        assert descriptions_of(tree) == ({}, {})

    @pytest.mark.parametrize("nothing", [
        "&#8203;", "&#xFEFF; &#8203;", " | ", "&mdash; &bull; ...", "&#x1F600;",
        # the only letters come after the cap
        "-" * 1000 + " words",
    ])
    def test_a_text_with_no_letter_or_digit_gives_no_description(self, nothing):
        section = f"<p>{link('Finance', 'Intro.pdf')}{nothing}{link('Finance', 'Travel-Policy.pdf')}</p>"
        tree = finance_tree(section + "<h2>Travel</h2>" + section)

        assert descriptions_of(tree) == ({}, {})

    @pytest.mark.parametrize("text", ["7", "日", "| 2 |", "-" * 999 + "a"])
    def test_a_text_with_one_letter_or_digit_stays_a_description(self, text):
        tree = finance_tree(f"<p>{text}</p>" + link("Finance", "Intro.pdf"))

        assert descriptions_of(tree)[0] == {"Finance": text}

    def test_a_sub_area_page_with_no_letter_or_digit_gives_no_description(self):
        pages = pages_with(**{"Hiring.aspx": ("p-hiring", "<p>&#8203;</p>" + link("People", "Hiring-Guide.pdf"))})

        assert descriptions_of(portal_tree(walked(PortalBackend(pages)))) == ({}, {})

    @pytest.mark.parametrize("unreadable, state", [(set(), STATE_OK), ({"Hiring.aspx"}, STATE_PARTIAL)])
    def test_a_failing_description_step_keeps_the_state_and_the_area_tags(self, monkeypatch, caplog,
                                                                          unreadable, state):
        backend = PortalBackend(pages_with(**{
            "Finance.aspx": ("p-finance", "<p>Money.</p>" + link("Finance", "Intro.pdf")),
        }))
        backend.unreadable = unreadable
        result = walked(backend)
        expected = classify(EPAM_POLICY, result)

        def broken(self, heading=""):
            raise ValueError("secret page text")

        monkeypatch.setattr(site_profiles._HeadingLinks, "description", broken)
        with caplog.at_level(logging.WARNING, logger=site_profiles.__name__):
            read = classify(EPAM_POLICY, result)

        assert expected.area_descriptions
        assert (read.state, read.reason, read.warnings) == (state, "", expected.warnings)
        assert (read.file_pairs, read.page_pairs) == (expected.file_pairs, expected.page_pairs)
        assert (read.area_descriptions, read.sub_area_descriptions) == ({}, {})
        tree = portal_tree(result)
        assert descriptions_of(tree) == ({}, {})
        assert tree.get("descriptions_truncated") is True
        assert "ValueError" in caplog.text
        assert "secret page text" not in caplog.text

    @pytest.mark.parametrize("failing, areas, sub_areas", [
        ({"Money."}, {"People": "Staff."}, {("People", "Hiring"): "From the page."}),
        # the text under the heading never takes the place of the sub-area page
        ({"From the page."}, {"Finance": "Money.", "People": "Staff."}, {}),
        ({"Money.", "From the page."}, {"People": "Staff."}, {}),
    ])
    def test_an_unreadable_description_removes_only_the_text_of_its_page(self, monkeypatch, caplog,
                                                                         failing, areas, sub_areas):
        result = walked(PortalBackend(pages_with(**{
            "Finance.aspx": ("p-finance", "<p>Money.</p>" + link("Finance", "Intro.pdf")),
            "People.aspx": ("p-people", "<p>Staff.</p>" + page_link("Hiring.aspx") + "<h3>Hiring</h3>"
                            "<p>From the heading.</p>" + link("People", "EPAM_BackgroundCheckScreening.pdf")),
            "Hiring.aspx": ("p-hiring", "<p>From the page.</p>" + link("People", "Hiring-Guide.pdf")),
        })))
        original = site_profiles._HeadingLinks.description

        def broken(self, heading=""):
            text = original(self, heading)
            if text in failing:
                raise ValueError("secret page text")
            return text

        monkeypatch.setattr(site_profiles._HeadingLinks, "description", broken)
        with caplog.at_level(logging.WARNING, logger=site_profiles.__name__):
            tree = portal_tree(result)

        assert tree["state"] == STATE_OK
        assert descriptions_of(tree) == (areas, sub_areas)
        assert tree.get("descriptions_truncated") is True
        messages = [record.getMessage() for record in caplog.records if record.name == site_profiles.__name__]
        assert len(messages) == 1
        assert f"{len(failing)} portal page(s)" in messages[0] and "ValueError" in messages[0]
        assert "secret page text" not in caplog.text

    def test_an_error_outside_the_pages_of_the_description_step_keeps_the_areas(self, monkeypatch):
        result = walked(PortalBackend(pages_with(**{
            "Finance.aspx": ("p-finance", "<p>Money.</p>" + link("Finance", "Intro.pdf")),
        })))
        expected = classify(EPAM_POLICY, result)

        def broken(area_reads, sub_pages):
            raise ValueError("secret page text")

        monkeypatch.setattr(site_profiles, "_descriptions", broken)
        read = classify(EPAM_POLICY, result)
        tree = portal_tree(result)

        assert (read.state, read.file_pairs, read.page_pairs) == (STATE_OK, expected.file_pairs, expected.page_pairs)
        assert descriptions_of(tree) == ({}, {})
        assert tree.get("descriptions_truncated") is True

    def test_the_text_is_plain_with_blocks_as_word_borders_and_any_script_kept(self):
        tree = finance_tree("<p>Prévention — 日本</p><ul><li>un<b>us</b>ual</li><li>😀&amp;</li></ul>"
                            "line<br/>break\x00 end" + link("Finance", "Intro.pdf"))

        assert descriptions_of(tree)[0] == {"Finance": "Prévention — 日本 unusual 😀& line break end"}

    @pytest.mark.parametrize("length", [999, 1000, 1001, 10000])
    def test_a_long_description_is_cut_to_the_cap(self, length):
        tree = finance_tree("<p>" + "日" * length + "</p>" + link("Finance", "Intro.pdf"))

        assert site_profiles.MAX_DESCRIPTION_CHARS == 1000
        assert descriptions_of(tree)[0] == {"Finance": "日" * min(length, 1000)}

    def test_a_cut_description_never_ends_with_a_space(self):
        tree = finance_tree("a" * 999 + " tail" + link("Finance", "Intro.pdf"))

        assert descriptions_of(tree)[0] == {"Finance": "a" * 999}

    def test_a_blank_heading_keeps_the_section_a_repeated_one_joins_and_a_long_one_matches_its_sub_area(self):
        long_heading = "H" * 130
        tree = finance_tree("<h2>Travel</h2><p>One.</p><h3> </h3><p>Two.</p>" + link("Finance", "Travel-Policy.pdf")
                            + f"<h2>{long_heading}</h2><p>Long.</p>" + link("Finance", "Intro.pdf")
                            + "<h2>Travel</h2><p>Three.</p>")

        assert descriptions_of(tree) == ({}, {("Finance", "H" * 120): "Long.",
                                              ("Finance", "Travel"): "One. Two. Three."})

    @pytest.mark.parametrize("intro, expected", [
        ("<p>From the page.</p>", {("People", "Hiring"): "From the page."}),
        ("", {}),
    ])
    def test_a_sub_area_with_a_page_of_its_own_takes_only_the_text_of_that_page(self, intro, expected):
        pages = pages_with(**{
            "People.aspx": ("p-people", page_link("Hiring.aspx") + "<h3>Hiring</h3><p>From the heading.</p>"
                            + link("People", "EPAM_BackgroundCheckScreening.pdf")),
            "Hiring.aspx": ("p-hiring", intro + link("People", "Hiring-Guide.pdf")),
        })

        assert descriptions_of(portal_tree(walked(PortalBackend(pages)))) == ({}, expected)

    def test_an_unread_page_gives_no_description_and_no_heading_text_takes_its_place(self):
        backend = PortalBackend(pages_with(**{
            "Finance.aspx": ("p-finance", "<p>Money.</p>" + link("Finance", "Intro.pdf")),
            "People.aspx": ("p-people", "<p>Staff.</p>" + page_link("Hiring.aspx") + "<h3>Hiring</h3>"
                            "<p>From the heading.</p>" + link("People", "EPAM_BackgroundCheckScreening.pdf")),
            "Hiring.aspx": ("p-hiring", "<p>From the page.</p>" + link("People", "Hiring-Guide.pdf")),
        }))
        backend.unreadable = {"Finance.aspx", "Hiring.aspx"}

        assert descriptions_of(portal_tree(walked(backend))) == ({"People": "Staff."}, {})

    def test_a_sub_area_page_of_two_areas_describes_both_sub_areas(self):
        pages = pages_with(**{
            "Finance.aspx": ("p-finance", page_link("Hiring.aspx") + link("Finance", "Intro.pdf")),
            "Hiring.aspx": ("p-hiring", "<p>Shared.</p>" + link("People", "Hiring-Guide.pdf")),
        })

        assert descriptions_of(portal_tree(walked(PortalBackend(pages))))[1] == {
            ("Finance", "Hiring"): "Shared.", ("People", "Hiring"): "Shared."}

    @pytest.mark.parametrize("budget, areas, sub_areas, cut", [
        (10, {"A": "aaaa", "B": "b"}, {("A", "x"): "xxxxx"}, False),
        (9, {"A": "aaaa"}, {("A", "x"): "xxxxx"}, True),
        # the last text would fit, but nothing follows the first one that does not
        (8, {"A": "aaaa"}, {}, True),
        (0, {}, {}, True),
    ])
    def test_the_descriptions_of_a_tree_stop_at_its_character_budget(self, monkeypatch, budget, areas, sub_areas, cut):
        monkeypatch.setattr(site_profiles, "MAX_TREE_DESCRIPTION_CHARS", budget)
        read = ProfileRead(EPAM_POLICY, STATE_OK, area_names={"A", "B"}, sub_area_pairs={("A", "x")},
                           area_descriptions={"A": "aaaa", "B": "b"}, sub_area_descriptions={("A", "x"): "xxxxx"})

        tree = build_tree(EPAM_POLICY, STATE_OK, read=read, tally=Tally())

        assert descriptions_of(tree) == (areas, sub_areas)
        assert tree.get("descriptions_truncated", False) is cut
        assert "truncated" not in tree

    @pytest.mark.parametrize("count, cut", [(100, False), (101, True)])
    def test_the_tree_holds_a_hundred_descriptions_of_the_longest_size(self, count, cut):
        names = [f"A{number:03d}" for number in range(count)]
        read = ProfileRead(EPAM_POLICY, STATE_OK, area_names=set(names),
                           area_descriptions={name: "d" * 1000 for name in names})

        tree = build_tree(EPAM_POLICY, STATE_OK, read=read, tally=Tally())

        assert len(descriptions_of(tree)[0]) == 100
        assert tree.get("descriptions_truncated", False) is cut


class TestHeadingLinks:
    def test_a_blank_heading_keeps_the_heading_above(self):
        html = ('<h2>Hiring</h2><h3> </h3><a href="/a.pdf">A</a><h4>&nbsp;</h4><h3></h3>'
                '<a href="/b.pdf">B</a><h2>Exit</h2><a href="/c.pdf">C</a>')

        assert [heading for _, _, heading in _read_html(html).links] == ["Hiring", "Hiring", "Exit"]

    def test_a_blank_heading_before_any_heading_leaves_no_heading(self):
        assert [heading for _, _, heading in _read_html('<h2></h2><a href="/a.pdf">A</a>').links] == [""]


class TestFileKeys:
    @pytest.mark.parametrize("path, expected", [
        ("/drives/d/root:/Finance/Intro.pdf", "Finance"),
        ("/drives/d/root:/Finance/Sub/Intro.pdf", "Finance"),
        ("/drives/d/root:/Fin%20ance/Intro.pdf", "Fin ance"),
        ("/drives/d/root:/Финансы/a.pdf", "Финансы"),
        ("/drives/d/root:/Loose.pdf", UNASSIGNED),
        ("/drives/d/root:", UNASSIGNED),
        ("/Finance/Intro.pdf", UNASSIGNED),
        ("", UNASSIGNED),
        (None, UNASSIGNED),
        (["root:/A/b.pdf"], UNASSIGNED),
    ])
    def test_the_document_type_is_the_first_folder_below_the_library_root(self, path, expected):
        assert document_type_of(path) == expected

    @pytest.mark.parametrize("name, known, expected", [
        ("Policy-IN.pdf", {"policy.pdf": "Policy.pdf"}, ("IN", "Policy.pdf")),
        ("policy-in.PDF", {"policy.pdf": "Policy.pdf"}, ("IN", "Policy.pdf")),
        ("A-B-IT.pdf", {"a-b.pdf": "A-B.pdf"}, ("IT", "A-B.pdf")),
        ("Политика-IN.pdf", {"политика.pdf": "Политика.pdf"},
         ("IN", "Политика.pdf")),
        ("Policy-IN", {"policy": "Policy"}, ("IN", "Policy")),
        # no global file: the suffix is a department, not a country
        ("Security-IT.pdf", {}, None),
        ("Security-IT.pdf", {"other.pdf": "Other.pdf"}, None),
        ("Policy-IN.docx", {"policy.pdf": "Policy.pdf"}, None),
        ("Policy-USA.pdf", {"policy.pdf": "Policy.pdf"}, None),
        ("Policy-1N.pdf", {"policy.pdf": "Policy.pdf"}, None),
        ("Policy-I.pdf", {"policy.pdf": "Policy.pdf"}, None),
        ("-IN.pdf", {".pdf": "x"}, None),
        ("Policy.pdf", {"policy.pdf": "Policy.pdf"}, None),
        (None, {}, None),
        (5, {}, None),
    ])
    def test_a_country_version_needs_a_known_global_file(self, name, known, expected):
        assert country_version_of(name, known) == expected

    def test_a_global_file_has_the_global_variant_and_no_global_policy(self):
        known = {"policy.pdf": "Policy.pdf"}

        assert file_keys("/drives/d/root:/Finance/Policy.pdf", "Policy.pdf", known) == {
            "document_type": "Finance", "country_variant": "GLOBAL"}

    def test_a_country_version_names_its_country_and_its_global_policy(self):
        known = {"policy.pdf": "Policy.pdf", "policy-in.pdf": "Policy-IN.pdf"}

        assert file_keys("/drives/d/root:/People/Policy-IN.pdf", "Policy-IN.pdf", known) == {
            "document_type": "People", "country_variant": "IN", "global_policy": "Policy.pdf"}

    def test_a_country_version_of_the_portal_files_names_its_global_policy(self):
        known = {"epam_backgroundcheckscreening.pdf": "EPAM_BackgroundCheckScreening.pdf"}

        keys = file_keys("/drives/d/root:/People/x", "EPAM_BackgroundCheckScreening-IN.pdf", known)

        assert keys["country_variant"] == "IN"
        assert keys["global_policy"] == "EPAM_BackgroundCheckScreening.pdf"


class TestTree:
    def read_with(self, areas, sub_area_pairs=()):
        return ProfileRead(EPAM_POLICY, STATE_OK, area_names=set(areas), sub_area_pairs=set(sub_area_pairs))

    def test_the_tree_holds_names_counts_and_the_document_ids_of_each_sub_area(self):
        read = self.read_with({"Finance", "People"}, {("People", "Empty")})
        tally = Tally()
        tally.add("b", {("Finance", "Travel")})
        tally.add("a", {("Finance", "Travel"), ("Finance", "Expenses")})
        tally.add_unassigned("c")

        tree = build_tree(EPAM_POLICY, STATE_OK, read=read, tally=tally, built_at=BUILT_AT)

        assert tree == {
            "profile": "epam_policy", "state": "ok", "reason": "", "built_at": BUILT_AT,
            "documents": 2, "unassigned": 1,
            "areas": [
                {"name": "Finance", "documents": 2, "sub_areas": [
                    {"name": "Expenses", "documents": 1, "items": ["a"]},
                    {"name": "Travel", "documents": 2, "items": ["a", "b"]}]},
                {"name": "People", "documents": 0, "sub_areas": [{"name": "Empty", "documents": 0, "items": []}]}]}
        assert json.loads(json.dumps(tree)) == tree

    @pytest.mark.parametrize("state, reason", [(STATE_FALLBACK, REASON_NO_AREA_LINKS), (STATE_OFF, "")])
    def test_a_state_without_areas_has_an_empty_tree_whatever_was_found(self, state, reason):
        tally = Tally()
        tally.add("a", {("Finance", "Travel")})

        tree = build_tree(EPAM_POLICY, state, reason, self.read_with({"Finance"}), tally, built_at=BUILT_AT)

        assert tree == {"profile": "epam_policy", "state": state, "reason": reason, "built_at": BUILT_AT,
                        "areas": [], "documents": 0, "unassigned": 0}

    @pytest.mark.parametrize("state", [STATE_OK, STATE_PARTIAL, STATE_FALLBACK, STATE_OFF])
    def test_every_tree_is_stamped_with_the_utc_time_it_was_built_in_a_fixed_width(self, state):
        before = datetime.now(timezone.utc)

        built_at = build_tree(EPAM_POLICY, state, read=self.read_with({"Finance"}), tally=Tally())["built_at"]

        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}\+00:00", built_at)
        assert before <= datetime.fromisoformat(built_at) <= datetime.now(timezone.utc)

    @pytest.mark.parametrize("count, truncated", [(4999, False), (5000, False), (5001, True), (50000, True)])
    def test_the_tree_keeps_at_most_the_places_cap(self, count, truncated):
        tally = Tally()
        for number in range(count):
            tally.add(f"doc{number:05d}", {("Finance", "Travel")})

        tree = build_tree(EPAM_POLICY, STATE_OK, read=self.read_with({"Finance"}), tally=tally)

        sub_area = tree["areas"][0]["sub_areas"][0]
        assert site_profiles.MAX_TREE_PLACES == 5000
        assert sub_area["items"] == [f"doc{number:05d}" for number in range(min(count, 5000))]
        assert (sub_area["documents"], tree["areas"][0]["documents"], tree["documents"]) == (count, count, count)
        assert tree.get("truncated", False) is truncated

    def test_the_places_cap_holds_over_all_areas_and_counts_a_shared_document_in_each_place(self, monkeypatch):
        monkeypatch.setattr(site_profiles, "MAX_TREE_PLACES", 3)
        tally = Tally()
        tally.add("a", {("A", "x"), ("A", "y")})
        tally.add("b", {("A", "x"), ("A", "y")})
        tally.add("c", {("B", "z")})

        tree = build_tree(EPAM_POLICY, STATE_OK, read=self.read_with({"A", "B"}), tally=tally)

        assert [(sub["name"], sub["items"], sub["documents"]) for area in tree["areas"]
                for sub in area["sub_areas"]] == [("x", ["a", "b"], 2), ("y", ["a"], 2), ("z", [], 1)]
        assert tree["truncated"] is True

    def test_a_partial_run_keeps_its_areas(self):
        tally = Tally()
        tally.add("a", {("Finance", "Travel")})

        tree = build_tree(EPAM_POLICY, STATE_PARTIAL, read=self.read_with({"Finance"}), tally=tally)

        assert tree["state"] == "partial" and tree["areas"][0]["name"] == "Finance"

    @pytest.mark.parametrize("count, truncated", [(MAX_TREE_AREAS - 1, False), (MAX_TREE_AREAS, False),
                                                  (MAX_TREE_AREAS + 1, True), (MAX_TREE_AREAS * 10, True)])
    def test_the_tree_keeps_at_most_the_area_cap(self, count, truncated):
        read = self.read_with({f"Area{number:05d}" for number in range(count)})

        tree = build_tree(EPAM_POLICY, STATE_OK, read=read, tally=Tally())

        assert len(tree["areas"]) == min(count, MAX_TREE_AREAS)
        assert tree["areas"][0]["name"] == "Area00000"
        assert tree.get("truncated", False) is truncated

    @pytest.mark.parametrize("count, truncated", [(MAX_TREE_SUB_AREAS - 1, False), (MAX_TREE_SUB_AREAS, False),
                                                  (MAX_TREE_SUB_AREAS + 1, True)])
    def test_the_tree_keeps_at_most_the_sub_area_cap(self, count, truncated):
        tally = Tally()
        for number in range(count):
            tally.add(f"doc{number}", {("Finance", f"Sub{number:05d}")})

        tree = build_tree(EPAM_POLICY, STATE_OK, read=self.read_with({"Finance"}), tally=tally)

        assert len(tree["areas"][0]["sub_areas"]) == min(count, MAX_TREE_SUB_AREAS)
        assert tree["documents"] == count
        assert tree.get("truncated", False) is truncated

    def test_the_sub_area_cap_holds_over_all_areas(self):
        tally = Tally()
        for number in range(MAX_TREE_SUB_AREAS):
            tally.add(f"a{number}", {("A", f"Sub{number:05d}")})
        tally.add("b", {("B", "Extra")})

        tree = build_tree(EPAM_POLICY, STATE_OK, read=self.read_with({"A", "B"}), tally=tally)

        assert [len(area["sub_areas"]) for area in tree["areas"]] == [MAX_TREE_SUB_AREAS, 0]
        assert tree["truncated"] is True


# The live portal: no Areas page and no Home page. The areas are the Parent Pages whose title is a profile title
PARENT_PAGES = "/sites/policy/SitePages/Policy/Parent Pages"
LIST_ROOT = "/sites/policy/epam regulations"
LIST_LINK = "https://epam.sharepoint.com/sites/policy/EPAM%20Regulations"
AREA_TITLES = EPAM_POLICY.area_titles


def parent_page(title, file_name=None, folder=PARENT_PAGES):
    file_name = file_name or f"{title}.aspx"
    return SitePage(page_id=f"id-{folder}/{file_name}", title=title,
                    url=f"https://epam.sharepoint.com{quote(folder)}/{quote(file_name)}", path=f"{folder}/{file_name}")


def live_pages(skip=()):
    """The 14 area pages (the file name of Health & Safety Management drops the ampersand and keeps two spaces),
    Generative AI (also titled AI Compliance) and Corporate Governance, and pages outside the folder."""
    pages = [parent_page(title, "Health  Safety Management.aspx" if title.startswith("Health") else None)
             for title in AREA_TITLES if title not in skip]
    pages += [parent_page("AI Compliance", "Generative AI.aspx"), parent_page("Corporate Governance")]
    pages += [parent_page("Security", "Security Certificate.aspx", f"{PARENT_PAGES}/Certificates"),
              parent_page("Welcome", folder="/sites/policy/SitePages"),
              parent_page("Data Privacy", folder="/sites/policy/SitePages/Policy")]
    return pages


def live_result(pages=None):
    pages = live_pages() if pages is None else pages
    return SitePagesResult(listed_pages=pages, pages=list(pages))


def list_item(name, areas, item_id="item"):
    return LibraryEntry(list_name="EPAM Regulations", item_id=item_id, path=f"{LIST_ROOT}/{name}".casefold(),
                        name=name.casefold(), metadata={} if areas is None else {TAG_KEY: areas}, root=LIST_ROOT)


def list_index(*entries):
    index = LibraryIndex()
    for entry in entries:
        index.add(entry)
    return index


def library_file(name, item_id, link=None):
    return {"Name": name, "Path": f"/drives/d/root:/{name}", "id": item_id,
            "Link": link or f"{LIST_LINK}/{quote(name)}"}


class Reader:
    """The function classify calls to read the list: it counts its calls."""

    def __init__(self, index=None, error=None):
        self.index, self.error, self.calls = index, error, 0

    def __call__(self):
        self.calls += 1
        if self.error:
            raise self.error
        return self.index


# Cases A to D of the live portal: each file, and below it the names of its DocumentArea value
VIEWER_LINK = "https://epam.sharepoint.com/sites/policy/_layouts/15/Doc.aspx?sourcedoc=%7Babc%7D"
LIVE_FILES = (
    library_file("Privacy And Security.docx", "d-a"),
    library_file("Quality.pdf", "d-b"),
    library_file("Governance.pdf", "d-c"),
    library_file("Viewer.docx", "d-d", VIEWER_LINK),
)
LIVE_INDEX = list_index(
    list_item("Privacy And Security.docx", ["Data Privacy", "Security"], "i-a"),
    list_item("Quality.pdf", ["corporate governance", "quality   management"], "i-b"),
    list_item("Governance.pdf", "Corporate Governance", "i-c"),
    list_item("Viewer.docx", ["Security"], "i-d"),
    # a list item with no file in the run: it puts the category value on three areas, so it is no sub-area
    list_item("Family.pdf", ["Risk Management", "Information Management", "Corporate Governance"], "i-e"))


def live_read(index=LIVE_INDEX, pages=None):
    read = classify(EPAM_POLICY, live_result(pages), Reader(index))
    for entry in LIVE_FILES:
        read.tag_file(entry["id"], entry)
    return read


class TestTagColumnAreas:
    def test_the_profile_lists_fourteen_titles_and_keeps_the_commas_of_one(self):
        assert len(AREA_TITLES) == 14 and len(set(AREA_TITLES)) == 14
        assert "Life Sciences, Healthcare, GxP" in AREA_TITLES and "Life Sciences" not in AREA_TITLES
        assert (EPAM_POLICY.area_folder, EPAM_POLICY.tag_list, EPAM_POLICY.tag_column) == (
            "SitePages/Policy/Parent Pages", "EPAM Regulations", "DocumentArea")

    def test_the_other_profile_fields_default_to_empty_so_the_old_rules_stay(self):
        plain = site_profiles.SiteProfile("x", "h", "/p", "s", "Areas", "Areas.aspx")

        assert (plain.area_folder, plain.area_titles, plain.tag_list, plain.tag_column) == ("", (), "", "")

    def test_the_live_layout_is_ok_with_fourteen_areas_and_ai_compliance_once(self):
        reader = Reader(LIVE_INDEX)

        read = classify(EPAM_POLICY, live_result(), reader)

        assert (read.state, read.reason, read.warnings, reader.calls) == (STATE_OK, "", [], 1)
        assert read.tags_areas and read.area_names == set(AREA_TITLES)
        assert len(read.area_names) == 14
        assert read.sub_area_pairs == set()

    def test_the_pages_of_an_area_title_tag_that_area_and_other_pages_tag_nothing(self):
        read = classify(EPAM_POLICY, live_result(), Reader(LIVE_INDEX))

        assert read.page_tags(parent_page("AI Compliance", "Generative AI.aspx").page_id)["area"] == "AI Compliance"
        assert read.page_tags(parent_page("AI Compliance").page_id)["area"] == "AI Compliance"
        health = parent_page("Health & Safety Management", "Health  Safety Management.aspx")
        assert read.page_tags(health.page_id) == {"area": "Health & Safety Management", "sub_area": "",
                                                  "section_path": "Health & Safety Management",
                                                  "section": "Health & Safety Management"}
        assert read.page_tags(parent_page("Corporate Governance").page_id)["area"] == UNASSIGNED
        assert read.page_tags(parent_page("Welcome", folder="/sites/policy/SitePages").page_id)["area"] == UNASSIGNED

    def test_case_a_a_document_in_two_areas_has_both_and_the_tree_lists_it_under_both(self):
        read = live_read()
        tally = Tally()
        tally.add("d-a", read.file_pairs["d-a"])

        assert read.file_tags("d-a") == {"area": "Data Privacy; Security", "sub_area": "",
                                         "section_path": "Data Privacy; Security", "section": "Data Privacy; Security"}
        tree = build_tree(EPAM_POLICY, read.state, read=read, tally=tally, built_at=BUILT_AT)
        by_name = {area["name"]: area for area in tree["areas"]}
        assert len(tree["areas"]) == 14 and tree["documents"] == 1
        assert by_name["Data Privacy"] == {"name": "Data Privacy", "documents": 1, "sub_areas": [], "items": ["d-a"]}
        assert by_name["Security"] == {"name": "Security", "documents": 1, "sub_areas": [], "items": ["d-a"]}
        assert by_name["Risk Management"] == {"name": "Risk Management", "documents": 0, "sub_areas": []}
        assert json.loads(json.dumps(tree)) == tree

    def test_case_b_names_match_without_case_and_with_runs_of_spaces_and_an_unknown_name_is_ignored(self):
        read = live_read()

        assert read.file_pairs["d-b"] == frozenset({("Quality Management", "")})
        assert read.file_tags("d-b")["area"] == "Quality Management"

    def test_case_c_a_document_with_only_an_unknown_name_is_unassigned_and_the_name_is_no_area(self):
        read = live_read()

        assert "d-c" not in read.file_pairs
        assert read.file_tags("d-c") == {"area": UNASSIGNED, "sub_area": UNASSIGNED}
        assert "Corporate Governance" not in read.area_names

    def test_case_d_a_viewer_link_finds_no_list_item_so_the_document_is_unassigned(self):
        read = live_read()

        assert "d-d" not in read.file_pairs
        assert read.file_tags("d-d")["area"] == UNASSIGNED

    def test_a_title_with_no_page_stays_out_of_the_tree_and_one_warning_names_it(self):
        read = classify(EPAM_POLICY, live_result(live_pages(skip=("Risk Management",))), Reader(LIVE_INDEX))

        assert read.state == STATE_OK and "Risk Management" not in read.area_names
        assert read.warnings == ["The portal profile found no area page for 1 area name(s): Risk Management. "
                                 "Their documents are Unassigned"]

    def test_a_document_named_for_an_area_with_no_page_keeps_only_the_areas_with_a_page(self):
        index = list_index(list_item("A.pdf", ["Risk Management", "Security"]))
        read = classify(EPAM_POLICY, live_result(live_pages(skip=("Risk Management",))), Reader(index))
        read.tag_file("d", library_file("A.pdf", "d"))

        assert read.file_pairs["d"] == frozenset({("Security", "")})

    def test_the_warning_for_many_titles_shows_five_and_counts_the_rest(self):
        # AI Compliance stays: the Generative AI page carries that title too
        skip = AREA_TITLES[1:8]
        read = classify(EPAM_POLICY, live_result(live_pages(skip=skip)), Reader(LIVE_INDEX))

        assert read.warnings == [
            "The portal profile found no area page for 7 area name(s): " + ", ".join(skip[:5])
            + " and 2 more. Their documents are Unassigned"]

    def test_a_page_in_a_sub_folder_or_outside_the_folder_is_no_area_page(self):
        pages = [parent_page("Security", "Security Certificate.aspx", f"{PARENT_PAGES}/Certificates"),
                 parent_page("Security", folder="/sites/policy/SitePages"),
                 parent_page("Security", folder=PARENT_PAGES + " 2"),
                 parent_page("Corporate Governance")]
        reader = Reader(LIVE_INDEX)

        read = classify(EPAM_POLICY, live_result(pages), reader)

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_LANDING_NOT_LISTED)
        assert reader.calls == 0

    def test_the_folder_and_the_title_are_compared_without_case_and_with_runs_of_spaces(self):
        page = parent_page("  data   PRIVACY ", folder=PARENT_PAGES.upper())

        read = classify(EPAM_POLICY, live_result([page]), Reader(LIVE_INDEX))

        assert read.state == STATE_OK and read.area_names == {"Data Privacy"}

    def test_no_matching_parent_page_is_landing_not_listed_with_its_warning_and_no_read(self):
        reader = Reader(LIVE_INDEX)

        read = classify(EPAM_POLICY, live_result([parent_page("Corporate Governance")]), reader)

        assert (read.state, read.reason, reader.calls) == (STATE_FALLBACK, REASON_LANDING_NOT_LISTED, 0)
        assert read.warnings == [
            "The portal profile was not used: the Areas page, the Areas block of the Home page and the area "
            "pages of the portal are not on the site"]

    def test_a_reader_that_raises_is_structure_unreadable_and_the_log_holds_no_value(self, caplog):
        with caplog.at_level(logging.WARNING):
            read = classify(EPAM_POLICY, live_result(), Reader(error=RuntimeError("secret-column-name")))

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_STRUCTURE_UNREADABLE)
        assert [(record.getMessage(), record.args) for record in caplog.records] == [
            ("[SP-profile] the portal structure could not be read: RuntimeError", ("RuntimeError",))]

    @pytest.mark.parametrize("entries", [
        (), (list_item("A.pdf", None),), (list_item("A.pdf", "Corporate Governance"),),
        (list_item("A.pdf", ["Unknown", "QMS and ISMS Management"]),),
        (list_item("A.pdf", 5),), (list_item("A.pdf", [None, 7, {"x": 1}]),), (list_item("A.pdf", ""),),
        (list_item("A.pdf", ["Security\x00"]),)])
    def test_no_item_with_a_known_area_name_is_no_document_tagged(self, entries):
        read = classify(EPAM_POLICY, live_result(), Reader(list_index(*entries)))

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_NO_DOCUMENT_TAGGED)
        assert read.warnings == [
            "The portal profile was not used: the expected page elements are missing, "
            "no document is linked from an area page and no document names an area in the area column"]

    def test_an_empty_page_list_is_page_list_empty_and_the_list_is_not_read(self):
        reader = Reader(LIVE_INDEX)

        read = classify(EPAM_POLICY, SitePagesResult(), reader)

        assert (read.state, read.reason, read.warnings, reader.calls) == (
            STATE_FALLBACK, REASON_PAGE_LIST_EMPTY, [], 0)

    def test_without_a_reader_the_last_rule_is_off_and_the_site_is_landing_not_listed(self):
        read = classify(EPAM_POLICY, live_result())

        assert (read.state, read.reason) == (STATE_FALLBACK, REASON_LANDING_NOT_LISTED)

    def test_a_profile_with_no_area_titles_never_reads_the_list(self):
        plain = site_profiles.SiteProfile(
            EPAM_POLICY.name, EPAM_POLICY.host, EPAM_POLICY.path, EPAM_POLICY.short_host, "Areas", "Areas.aspx")
        reader = Reader(LIVE_INDEX)

        read = classify(plain, live_result(), reader)

        assert (read.state, read.reason, reader.calls) == (STATE_FALLBACK, REASON_LANDING_NOT_LISTED, 0)

    def test_an_areas_page_keeps_the_old_tree_and_the_reader_is_never_called(self):
        reader = Reader(error=AssertionError("the list must not be read"))
        result = walked()

        read = classify(EPAM_POLICY, result, reader)

        assert (read.state, reader.calls) == (STATE_OK, 0)
        assert read.area_index is None and read.area_names == {"Finance", "People"}
        assert read.file_pairs == classify(EPAM_POLICY, result).file_pairs

    def test_a_home_page_keeps_the_old_tree_and_the_reader_is_never_called(self):
        reader = Reader(error=AssertionError("the list must not be read"))
        pages = home_pages(page_link("Finance.aspx") + page_link("People.aspx"))

        read = classify(EPAM_POLICY, walked(PortalBackend(pages)), reader)

        assert (read.state, read.area_names, reader.calls) == (STATE_OK, {"Finance", "People"}, 0)

    def test_an_areas_page_beside_the_parent_pages_wins_and_the_reader_is_never_called(self):
        listed = [*live_pages(), parent_page("Areas", folder="/sites/policy/SitePages")]
        reader = Reader(LIVE_INDEX)

        read = classify(EPAM_POLICY, live_result(listed), reader)

        assert (read.reason, reader.calls) == (REASON_NO_AREA_LINKS, 0)

    def test_tag_file_does_nothing_without_an_index(self):
        plain = ProfileRead(EPAM_POLICY, STATE_OK)

        plain.tag_file("d", library_file("A.pdf", "d"))

        assert plain.file_pairs == {}

    @pytest.mark.parametrize("item_id", [None, ""])
    def test_tag_file_does_nothing_without_an_item_id(self, item_id):
        read = live_read()
        before = dict(read.file_pairs)

        read.tag_file(item_id, LIVE_FILES[0])

        assert read.file_pairs == before

    def test_tag_file_twice_gives_the_same_pairs(self):
        read = live_read()
        before = dict(read.file_pairs)

        read.tag_file("d-a", LIVE_FILES[0])

        assert read.file_pairs == before

    def test_a_list_item_without_the_column_leaves_the_file_unassigned(self):
        index = list_index(list_item("A.pdf", ["Security"]), list_item("B.pdf", None))
        read = classify(EPAM_POLICY, live_result(), Reader(index))
        read.tag_file("b", library_file("B.pdf", "b"))
        read.tag_file("x", library_file("Other.pdf", "x"))

        assert read.file_pairs == {}

    def test_a_name_that_two_items_share_is_ambiguous_and_the_file_is_unassigned(self):
        index = list_index(list_item("A.pdf", ["Security"], "i1"), list_item("A.pdf", ["Data Privacy"], "i2"))
        read = classify(EPAM_POLICY, live_result(), Reader(index))
        read.tag_file("a", {"Name": "A.pdf", "id": "a"})

        assert read.file_pairs == {}

    def test_non_ascii_names_match_even_when_a_case_change_alters_the_length(self):
        profile = site_profiles.SiteProfile(
            "x", "epam.sharepoint.com", "/sites/policy", "s", "Areas", "Areas.aspx",
            area_folder="SitePages/Policy/Parent Pages", area_titles=("Straße", "Ünï Çode"),
            tag_list="L", tag_column="C")
        pages = [parent_page("STRASSE"), parent_page("ünï   çode")]
        index = list_index(list_item("A.pdf", ["strasse", "ÜNÏ ÇODE", "STRAẞE"]))

        read = classify(profile, live_result(pages), Reader(index))
        read.tag_file("a", library_file("A.pdf", "a"))

        assert read.area_names == {"Straße", "Ünï Çode"}
        assert read.file_pairs["a"] == frozenset({("Straße", ""), ("Ünï Çode", "")})

    def test_tag_values_of_documents_on_an_area_itself_have_no_sub_area_and_the_area_as_section(self):
        assert tag_values([("B", ""), ("A", "")]) == {
            "area": "A; B", "sub_area": "", "section_path": "A; B", "section": "A; B"}

    def test_the_tree_places_cap_counts_the_ids_under_an_area_and_sets_truncated(self, monkeypatch):
        monkeypatch.setattr(site_profiles, "MAX_TREE_PLACES", 2)
        tally = Tally()
        for item_id in ("c", "a", "b"):
            tally.add(item_id, {("Security", "")})
        read = ProfileRead(EPAM_POLICY, STATE_OK, area_names={"Security"})

        tree = build_tree(EPAM_POLICY, STATE_OK, read=read, tally=tally, built_at=BUILT_AT)

        assert tree["areas"] == [{"name": "Security", "documents": 3, "sub_areas": [], "items": ["a", "b"]}]
        assert tree["truncated"] is True

    def test_an_area_with_documents_on_itself_and_in_a_sub_area_keeps_both(self):
        tally = Tally()
        tally.add("a", {("Security", "")})
        tally.add("b", {("Security", "Audits")})
        read = ProfileRead(EPAM_POLICY, STATE_OK, area_names={"Security"})

        tree = build_tree(EPAM_POLICY, STATE_OK, read=read, tally=tally, built_at=BUILT_AT)

        assert tree["areas"] == [{"name": "Security", "documents": 2, "items": ["a"], "sub_areas": [
            {"name": "Audits", "documents": 1, "items": ["b"]}]}]


PEOPLE = "Global People Management"


def sub_read(*values, skip=(), tag=True):
    """The read of a list with one item per value (file F<n>.pdf, drive item f<n>); each file is tagged when `tag`."""
    index = list_index(*(list_item(f"F{number}.pdf", value, f"i{number}") for number, value in enumerate(values)))
    read = classify(EPAM_POLICY, live_result(live_pages(skip=skip)), Reader(index))
    if tag:
        for number in range(len(values)):
            read.tag_file(f"f{number}", library_file(f"F{number}.pdf", f"f{number}"))
    return read


class TestSubAreasFromTheColumn:
    def test_a_value_on_one_area_is_a_sub_area_and_the_document_gets_the_pair(self):
        read = sub_read([PEOPLE, "Background Check Screening"], [PEOPLE, "Hiring"])

        assert read.file_pairs["f0"] == frozenset({(PEOPLE, "Background Check Screening")})
        assert read.file_tags("f0") == {
            "area": PEOPLE, "sub_area": "Background Check Screening",
            "section_path": f"{PEOPLE} / Background Check Screening", "section": "Background Check Screening"}
        assert read.sub_area_pairs == {(PEOPLE, "Background Check Screening"), (PEOPLE, "Hiring")}

    def test_the_owner_is_the_area_with_most_items(self):
        read = sub_read(["Security", "Audit"], ["Security", "Audit"], ["Data Privacy", "Audit"])

        assert read.sub_owner == {"audit": ("Security", "Audit")}
        assert read.file_pairs["f0"] == frozenset({("Security", "Audit")})

    def test_an_owner_tie_goes_to_the_first_area_name_in_sorted_order(self):
        read = sub_read(["Security", "Audit"], ["Data Privacy", "Audit"])

        assert read.sub_owner == {"audit": ("Data Privacy", "Audit")}
        assert read.file_pairs["f0"] == frozenset({("Security", "")})
        assert read.file_pairs["f1"] == frozenset({("Data Privacy", "Audit")})

    def test_a_sub_area_of_another_area_is_ignored_for_the_document(self):
        read = sub_read(["Security", "Audit"], ["Security", "Audit"], ["Data Privacy", "Audit"])

        assert read.file_pairs["f2"] == frozenset({("Data Privacy", "")})
        assert read.file_tags("f2")["sub_area"] == ""

    def test_a_document_in_an_area_with_no_sub_area_keeps_the_empty_pair(self):
        read = sub_read(["Security"], ["Security", "Audit"])

        assert read.file_pairs["f0"] == frozenset({("Security", "")})
        assert read.file_tags("f0") == {"area": "Security", "sub_area": "", "section_path": "Security",
                                        "section": "Security"}

    def test_a_document_with_only_extra_values_stays_unassigned(self):
        read = sub_read(["Security", "Audit"], ["Audit"])

        assert "f1" not in read.file_pairs
        assert read.file_tags("f1")["area"] == UNASSIGNED

    def test_the_tree_lists_each_sub_area_under_its_owner_with_document_counts(self):
        read = sub_read(["Security", "Audit"], ["Security", "Audit"], ["Security"])
        tally = Tally()
        for item_id, pairs in read.file_pairs.items():
            tally.add(item_id, pairs)

        tree = build_tree(EPAM_POLICY, read.state, read=read, tally=tally, built_at=BUILT_AT)

        security = {area["name"]: area for area in tree["areas"]}["Security"]
        assert security == {"name": "Security", "documents": 3, "items": ["f2"], "sub_areas": [
            {"name": "Audit", "documents": 2, "items": ["f0", "f1"]}]}
        assert json.loads(json.dumps(tree)) == tree

    def test_a_sub_area_with_no_document_in_the_run_is_in_the_tree(self):
        read = sub_read(["Security", "Audit"], tag=False)

        tree = build_tree(EPAM_POLICY, read.state, read=read, tally=Tally(), built_at=BUILT_AT)

        security = {area["name"]: area for area in tree["areas"]}["Security"]
        assert security["sub_areas"] == [{"name": "Audit", "documents": 0, "items": []}]

    def test_a_value_on_more_than_two_areas_is_a_category_and_no_sub_area(self):
        read = sub_read(["Data Privacy", "Governance"], ["Security", "Governance"], ["Risk Management", "Governance"])

        assert read.sub_owner == {} and read.sub_area_pairs == set()
        assert read.file_pairs["f0"] == frozenset({("Data Privacy", "")})

    def test_the_most_areas_of_a_sub_area_is_a_named_limit(self, monkeypatch):
        values = (["Data Privacy", "Audit"], ["Security", "Audit"])
        assert set(sub_read(*values).sub_owner) == {"audit"}

        monkeypatch.setattr(site_profiles, "MAX_SUB_AREA_PARENTS", 1)

        assert sub_read(*values).sub_owner == {}

    def test_a_value_on_no_area_is_a_category(self):
        read = sub_read(["Security"], ["Orphan"], ["Orphan"])

        assert read.sub_owner == {} and read.sub_area_pairs == set()
        assert "f1" not in read.file_pairs

    def test_an_area_title_with_no_page_is_never_a_sub_area(self):
        read = sub_read(["Security", "Risk Management", "Audit"], skip=("Risk Management",))

        assert read.sub_area_pairs == {("Security", "Audit")}
        assert read.file_pairs["f0"] == frozenset({("Security", "Audit")})

    def test_the_sub_area_rule_reads_the_structure_each_run_with_no_fixed_list(self):
        as_sub = sub_read(["Data Privacy", "Governance"], ["Data Privacy", "Governance"])
        as_category = sub_read(["Data Privacy", "Governance"], ["Security", "Governance"],
                               ["Risk Management", "Governance"])

        assert as_sub.sub_area_pairs == {("Data Privacy", "Governance")}
        assert as_category.sub_area_pairs == set()

    def test_the_areas_page_rule_gives_no_sub_owner(self):
        read = classify(EPAM_POLICY, walked(), Reader(error=AssertionError("the list must not be read")))

        assert read.sub_owner == {}

    def test_a_document_with_two_sub_areas_of_one_owner_keeps_both_joined_with_a_semicolon(self):
        read = sub_read(["Security", "Hiring", "Audit"])

        assert read.file_pairs["f0"] == frozenset({("Security", "Audit"), ("Security", "Hiring")})
        assert read.file_tags("f0")["sub_area"] == "Audit; Hiring"

    def test_a_document_with_two_areas_gets_one_pair_per_area(self):
        read = sub_read(["Data Privacy", "X"], ["Security", "Y"], ["Data Privacy", "Security", "X", "Y"])

        assert read.sub_owner == {"x": ("Data Privacy", "X"), "y": ("Security", "Y")}
        assert read.file_pairs["f2"] == frozenset({("Data Privacy", "X"), ("Security", "Y")})

    def test_a_value_repeated_in_one_item_counts_once(self):
        read = sub_read(["Security", "X", "x", "X"], ["Data Privacy", "X"])

        assert read.sub_owner == {"x": ("Data Privacy", "X")}

    def test_spellings_that_differ_in_case_or_spaces_are_one_sub_area_with_the_first_sorted_spelling(self):
        read = sub_read(["Security", "STRASSE AUDIT"], ["Security", "  Straße   Audit "],
                        ["Security", "strasse audit"])

        assert read.sub_area_pairs == {("Security", "STRASSE AUDIT")}
        assert read.file_pairs["f1"] == frozenset({("Security", "STRASSE AUDIT")})

    @pytest.mark.parametrize("extra", [None, 5, "", "   ", [None, 7, {"x": 1}], "Au\x00dit"])
    def test_a_value_that_is_no_usable_text_is_no_sub_area(self, extra):
        read = sub_read(["Security", extra], ["Security"])

        assert read.sub_owner == {} and read.sub_area_pairs == set()
        assert read.file_pairs["f0"] == frozenset({("Security", "")})

    def test_a_list_with_one_item_gives_its_sub_area(self):
        read = sub_read(["Security", "Audit"])

        assert read.sub_area_pairs == {("Security", "Audit")}

    def test_an_error_in_the_sub_area_step_warns_and_keeps_the_area_pairs(self, monkeypatch, caplog):
        def broken(*args):
            raise RuntimeError("secret-column-value")
        monkeypatch.setattr(site_profiles, "_sub_area_owners", broken)

        with caplog.at_level(logging.WARNING):
            read = sub_read(["Security", "Audit"])

        assert (read.state, read.reason) == (STATE_OK, "")
        assert read.file_pairs["f0"] == frozenset({("Security", "")})
        assert read.sub_area_pairs == set()
        assert read.warnings == ["The portal profile could not read the sub-areas: documents keep their areas only"]
        assert [(record.getMessage(), record.args) for record in caplog.records] == [
            ("[SP-profile] the sub-areas could not be read: RuntimeError", ("RuntimeError",))]
