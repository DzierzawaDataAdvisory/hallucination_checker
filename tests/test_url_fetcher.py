"""Tests for HTML metadata extraction (no network)."""
from __future__ import annotations

from services.url_fetcher import parse_html_metadata


# ---------------------------------------------------------------------------
# Schema.org JSON-LD
# ---------------------------------------------------------------------------

def test_jsonld_scholarly_article():
    html = """
    <html><head>
    <title>Wrong Title — Some Site</title>
    <script type="application/ld+json">
    {
        "@context": "https://schema.org",
        "@type": "ScholarlyArticle",
        "headline": "Eine Studie über Etwas",
        "author": [{"@type": "Person", "name": "Müller, Anna"},
                   {"@type": "Person", "name": "Schmidt, Bernd"}],
        "datePublished": "2021-05-12",
        "publisher": {"@type": "Organization", "name": "Springer"},
        "isPartOf": {"@type": "Periodical", "name": "Journal of Examples"},
        "identifier": "https://doi.org/10.1234/abc"
    }
    </script>
    </head><body></body></html>
    """
    out = parse_html_metadata(html, "https://example.com/article")
    assert out["title"] == "Eine Studie über Etwas"
    assert out["authors"] == ["Müller, Anna", "Schmidt, Bernd"]
    assert out["year"] == 2021
    assert out["publisher"] == "Springer"
    assert out["container_title"] == "Journal of Examples"
    assert out["doi"] == "10.1234/abc"
    assert out["type"] == "ScholarlyArticle"


def test_jsonld_graph_wrapper():
    """Schema.org @graph wraps multiple entities — pick the article one."""
    html = """
    <script type="application/ld+json">
    {"@context": "https://schema.org", "@graph": [
        {"@type": "WebSite", "name": "Some Site"},
        {"@type": "Article",
         "headline": "Article Title",
         "datePublished": "2020-01-01"}
    ]}
    </script>
    """
    out = parse_html_metadata(html, "https://example.com/")
    assert out["title"] == "Article Title"
    assert out["year"] == 2020


def test_jsonld_array_at_root():
    html = """
    <script type="application/ld+json">
    [{"@type": "BreadcrumbList"},
     {"@type": "Article", "headline": "Hi", "datePublished": "2019"}]
    </script>
    """
    out = parse_html_metadata(html, "https://example.com/")
    assert out["title"] == "Hi"
    assert out["year"] == 2019


def test_jsonld_doi_as_property_value_dict():
    html = """
    <script type="application/ld+json">
    {"@type": "Article",
     "headline": "x",
     "identifier": [{"@type": "PropertyValue",
                     "propertyID": "doi",
                     "value": "10.5555/zzz"}]}
    </script>
    """
    out = parse_html_metadata(html, "https://example.com/")
    assert out["doi"] == "10.5555/zzz"


# ---------------------------------------------------------------------------
# Highwire Press citation_* meta tags
# ---------------------------------------------------------------------------

def test_citation_meta_tags_arxiv_style():
    html = """
    <html><head>
    <title>arXiv:2104.00001</title>
    <meta name="citation_title" content="A Paper About Things">
    <meta name="citation_author" content="Doe, Jane">
    <meta name="citation_author" content="Roe, John">
    <meta name="citation_publication_date" content="2021/04/01">
    <meta name="citation_doi" content="10.48550/arXiv.2104.00001">
    <meta name="citation_journal_title" content="arXiv">
    </head><body></body></html>
    """
    out = parse_html_metadata(html, "https://arxiv.org/abs/2104.00001")
    assert out["title"] == "A Paper About Things"
    assert out["authors"] == ["Doe, Jane", "Roe, John"]
    assert out["year"] == 2021
    assert out["doi"] == "10.48550/arXiv.2104.00001"
    assert out["container_title"] == "arXiv"


def test_doi_url_prefix_stripped():
    html = """
    <meta name="citation_doi" content="https://doi.org/10.1/foo">
    """
    out = parse_html_metadata(html, "https://example.com/")
    assert out["doi"] == "10.1/foo"


def test_doi_with_doi_colon_prefix():
    html = """
    <meta name="citation_doi" content="doi:10.1/bar">
    """
    out = parse_html_metadata(html, "https://example.com/")
    assert out["doi"] == "10.1/bar"


def test_invalid_doi_value_returns_none():
    html = """
    <meta name="citation_doi" content="not-a-doi">
    """
    out = parse_html_metadata(html, "https://example.com/")
    assert out["doi"] is None


# ---------------------------------------------------------------------------
# Open Graph fallback
# ---------------------------------------------------------------------------

def test_open_graph_fallback_when_no_jsonld_or_citation():
    html = """
    <html><head>
    <title>Page Title</title>
    <meta property="og:title" content="OG Title">
    <meta property="og:site_name" content="My Blog">
    <meta property="article:published_time" content="2020-07-15T08:00:00Z">
    <meta property="article:author" content="A. Author">
    </head><body></body></html>
    """
    out = parse_html_metadata(html, "https://example.com/post")
    assert out["title"] == "OG Title"
    assert out["container_title"] == "My Blog"
    assert out["year"] == 2020
    assert out["authors"] == ["A. Author"]


def test_priority_jsonld_beats_og_beats_citation_beats_title():
    """JSON-LD headline wins even when og:title and citation_title also present."""
    html = """
    <title>HEAD title</title>
    <meta name="citation_title" content="CITATION title">
    <meta property="og:title" content="OG title">
    <script type="application/ld+json">
    {"@type": "Article", "headline": "JSONLD title"}
    </script>
    """
    out = parse_html_metadata(html, "https://example.com/")
    assert out["title"] == "JSONLD title"


# ---------------------------------------------------------------------------
# Bare <title> fallback
# ---------------------------------------------------------------------------

def test_bare_title_fallback():
    html = "<html><head><title>Only This</title></head><body></body></html>"
    out = parse_html_metadata(html, "https://example.com/")
    assert out["title"] == "Only This"
    assert out["authors"] == []
    assert out["year"] is None
    assert out["doi"] is None


def test_empty_page_returns_none_fields():
    html = "<html><head></head><body></body></html>"
    out = parse_html_metadata(html, "https://example.com/")
    assert out["title"] is None
    assert out["authors"] == []
    assert out["year"] is None


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------

def test_malformed_jsonld_is_ignored():
    """A broken JSON-LD block must not crash; fall through to other sources."""
    html = """
    <script type="application/ld+json">{not valid json,,</script>
    <title>Fallback Title</title>
    """
    out = parse_html_metadata(html, "https://example.com/")
    assert out["title"] == "Fallback Title"


def test_dublin_core_meta_tags():
    html = """
    <meta name="dc.title" content="DC Title">
    <meta name="dc.creator" content="DC Author">
    <meta name="dc.date" content="2018-03-22">
    """
    out = parse_html_metadata(html, "https://example.com/")
    assert out["title"] == "DC Title"
    assert out["authors"] == ["DC Author"]
    assert out["year"] == 2018


def test_url_canonicalized_from_og_url():
    html = '<meta property="og:url" content="https://canonical.example.com/x">'
    out = parse_html_metadata(html, "https://redirect.example.com/x")
    assert out["url"] == "https://canonical.example.com/x"


def test_url_falls_back_to_final_url_when_no_og_url():
    out = parse_html_metadata("<html></html>", "https://final.example.com/x")
    assert out["url"] == "https://final.example.com/x"
