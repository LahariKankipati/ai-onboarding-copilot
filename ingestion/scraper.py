"""
scraper.py — scrapes Supabase docs using their sitemap.xml.

WHY THE ORIGINAL FAILED:
Supabase docs are built with Next.js. The navigation links are injected
by JavaScript AFTER the page loads. BeautifulSoup only sees the raw HTML
before JS runs — so it found zero links.

FIX: Use the sitemap.xml which lists all URLs as plain XML.
No JS rendering needed — it's just a text file with every page URL.

Usage:
    python -m ingestion.scraper
"""

import json
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

import requests
from bs4 import BeautifulSoup
from loguru import logger
from tqdm import tqdm


@dataclass
class DocPage:
    """One cleaned page from the docs site."""
    url: str
    title: str
    section: str
    subsection: str
    content: str
    code_blocks: List[str] = field(default_factory=list)
    breadcrumb: List[str] = field(default_factory=list)
    word_count: int = 0

    def __post_init__(self):
        self.word_count = len(self.content.split())


class SupabaseScraper:
    """
    Scrapes Supabase docs via sitemap.xml — works even with JS-rendered sites.
    Caches all pages locally so you never re-scrape during development.
    """

    ALLOWED_PATH_PREFIXES = [
        "/docs/guides/",
        "/docs/reference/",
    ]

    SKIP_PATTERNS = [
        "/changelog", "/blog/", "/pricing", "/enterprise",
        "/customers", "/careers", "/about", "/partners",
        "/_next/", "/api/",
    ]

    MIN_WORDS = 30

    def __init__(
        self,
        base_url: str = "https://supabase.com",
        cache_dir: str = "./data/raw_pages",
        request_delay: float = 0.4,
    ):
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.delay = request_delay
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        })

    def scrape_all(self) -> List[DocPage]:
        """Main entry point — returns list of DocPage objects."""
        cache_file = self.cache_dir / "all_pages.json"

        if cache_file.exists():
            logger.info(f"Loading {cache_file} from cache (delete to re-scrape)")
            with open(cache_file) as f:
                raw = json.load(f)
            if raw:
                pages = [DocPage(**p) for p in raw]
                logger.info(f"Loaded {len(pages)} pages from cache")
                return pages
            else:
                logger.warning("Cache is empty — re-scraping")
                cache_file.unlink()

        logger.info(f"Fetching URLs from sitemap...")
        urls = self._get_urls_from_sitemap()
        logger.info(f"Found {len(urls)} doc URLs to scrape")

        if not urls:
            logger.error("No URLs found — using fallback list")
            urls = self._get_fallback_urls()

        pages = []
        failed = 0
        for url in tqdm(urls, desc="Scraping pages"):
            page = self._scrape_page(url)
            if page:
                pages.append(page)
            else:
                failed += 1
            time.sleep(self.delay)

        logger.info(f"Scraped {len(pages)} pages ({failed} skipped/failed)")

        with open(cache_file, "w") as f:
            json.dump([asdict(p) for p in pages], f, indent=2)
        logger.success(f"Saved {len(pages)} pages to {cache_file}")

        self._print_summary(pages)
        return pages

    def _get_urls_from_sitemap(self) -> List[str]:
        """Fetch all doc URLs from sitemap.xml (handles nested sitemaps)."""
        all_urls = set()

        try:
            resp = self.session.get(f"{self.base_url}/sitemap.xml", timeout=15)
            resp.raise_for_status()

            # Try lxml-xml parser first, fall back to html.parser
            try:
                soup = BeautifulSoup(resp.text, "lxml-xml")
            except Exception:
                soup = BeautifulSoup(resp.text, "html.parser")

            # Check for sitemap index (nested sitemaps)
            sitemap_tags = soup.find_all("sitemap")
            if sitemap_tags:
                logger.info(f"Sitemap index found with {len(sitemap_tags)} sub-sitemaps")
                for tag in sitemap_tags:
                    loc = tag.find("loc")
                    if loc:
                        sub_urls = self._fetch_sitemap(loc.text.strip())
                        all_urls.update(sub_urls)
            else:
                all_urls.update(self._parse_sitemap_urls(soup))

        except Exception as e:
            logger.error(f"Sitemap fetch failed: {e}")
            return []

        filtered = [u for u in sorted(all_urls) if self._is_doc_url(u)]
        logger.info(f"Filtered {len(filtered)} doc pages from {len(all_urls)} total")
        return filtered

    def _fetch_sitemap(self, sitemap_url: str) -> List[str]:
        try:
            resp = self.session.get(sitemap_url, timeout=15)
            resp.raise_for_status()
            try:
                soup = BeautifulSoup(resp.text, "lxml-xml")
            except Exception:
                soup = BeautifulSoup(resp.text, "html.parser")
            return self._parse_sitemap_urls(soup)
        except Exception as e:
            logger.warning(f"Sub-sitemap failed {sitemap_url}: {e}")
            return []

    def _parse_sitemap_urls(self, soup: BeautifulSoup) -> List[str]:
        return [loc.text.strip() for loc in soup.find_all("loc") if loc.text.strip()]

    def _is_doc_url(self, url: str) -> bool:
        # Must contain supabase.com
        if "supabase.com" not in url:
            return False
        # Must contain a docs path — check directly in the full URL
        if not any(p.strip("/") in url for p in self.ALLOWED_PATH_PREFIXES):
            return False
        # Skip non-content pages
        if any(skip in url for skip in self.SKIP_PATTERNS):
            return False
        # Skip URLs with query strings or fragments
        if "?" in url or "#" in url:
            return False
        return True

    def _get_fallback_urls(self) -> List[str]:
        """Hardcoded key pages — used if sitemap fails."""
        sections = [
            "/docs/guides/getting-started/quickstarts/nextjs",
            "/docs/guides/database/overview",
            "/docs/guides/database/tables",
            "/docs/guides/database/row-level-security",
            "/docs/guides/auth/overview",
            "/docs/guides/auth/social-login",
            "/docs/guides/auth/row-level-security",
            "/docs/guides/storage/overview",
            "/docs/guides/realtime/overview",
            "/docs/guides/functions/overview",
            "/docs/reference/javascript/introduction",
        ]
        return [f"{self.base_url}{s}" for s in sections]

    def _scrape_page(self, url: str) -> Optional[DocPage]:
        try:
            resp = self.session.get(url, timeout=20)
            resp.raise_for_status()
        except requests.HTTPError as e:
            if e.response.status_code == 404:
                return None
            logger.warning(f"HTTP {e.response.status_code}: {url}")
            return None
        except Exception as e:
            logger.warning(f"Failed {url}: {e}")
            return None

        soup = BeautifulSoup(resp.text, "lxml")

        title = self._get_title(soup)
        if not title:
            return None

        code_blocks = self._get_code_blocks(soup)

        # Remove noise before extracting prose
        for tag in soup.find_all(["pre", "code", "script", "style",
                                   "nav", "header", "footer", "aside"]):
            tag.decompose()
        for tag in soup.find_all(class_=re.compile(
                r"sidebar|navigation|breadcrumb|toc|menu|banner|"
                r"footer|header|cookie|advert|social", re.I)):
            tag.decompose()

        content = self._get_content(soup)
        if not content or len(content.split()) < self.MIN_WORDS:
            return None

        breadcrumb = self._get_breadcrumb(url)
        section = breadcrumb[0] if breadcrumb else "General"
        subsection = breadcrumb[-1] if len(breadcrumb) > 1 else title

        return DocPage(
            url=url,
            title=title,
            section=section,
            subsection=subsection,
            content=content,
            code_blocks=code_blocks,
            breadcrumb=breadcrumb,
        )

    def _get_title(self, soup: BeautifulSoup) -> Optional[str]:
        h1 = soup.find("h1")
        if h1:
            text = h1.get_text(strip=True)
            if text and len(text) > 2:
                return text

        title_tag = soup.find("title")
        if title_tag:
            text = re.sub(r"\s*[\|–\-]\s*Supabase.*$", "", title_tag.get_text(strip=True)).strip()
            if text and len(text) > 2:
                return text

        og = soup.find("meta", property="og:title")
        if og and og.get("content"):
            return og["content"].strip()

        return None

    def _get_code_blocks(self, soup: BeautifulSoup) -> List[str]:
        blocks = []
        for pre in soup.find_all("pre"):
            code_el = pre.find("code")
            text = (code_el or pre).get_text().strip()
            if not text or len(text) < 15:
                continue
            lang = ""
            if code_el and code_el.get("class"):
                for cls in code_el["class"]:
                    if cls.startswith("language-"):
                        lang = cls.replace("language-", "")
                        break
            blocks.append(f"```{lang}\n{text}\n```")
        return blocks

    def _get_content(self, soup: BeautifulSoup) -> str:
        for selector in [
            "article", "main",
            '[class*="prose"]', '[class*="content"]',
            '[class*="markdown"]', '[class*="article"]',
            '[role="main"]',
        ]:
            el = soup.select_one(selector)
            if el:
                text = re.sub(r"\s{2,}", " ", el.get_text(separator=" ", strip=True)).strip()
                if len(text.split()) >= self.MIN_WORDS:
                    return text

        body = soup.find("body")
        if body:
            return re.sub(r"\s{2,}", " ", body.get_text(separator=" ", strip=True)).strip()
        return ""

    def _get_breadcrumb(self, url: str) -> List[str]:
        path = url.replace(self.base_url, "").strip("/")
        return [
            s.replace("-", " ").title()
            for s in path.split("/")
            if s and s not in ("docs",)
        ]

    def _print_summary(self, pages: List[DocPage]) -> None:
        total_words = sum(p.word_count for p in pages)
        sections: dict = {}
        for p in pages:
            sections[p.section] = sections.get(p.section, 0) + 1

        print(f"\n{'─'*50}")
        print(f"Scraped {len(pages)} pages | {total_words:,} total words")
        print(f"\nPages per section:")
        for section, count in sorted(sections.items(), key=lambda x: -x[1]):
            bar = "█" * min(count, 30)
            print(f"  {section:<28} {bar} {count}")
        print(f"{'─'*50}")
        print(f"\nNext step: python -m ingestion.chunker")


if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    load_dotenv()

    scraper = SupabaseScraper(
        base_url=os.getenv("DOCS_BASE_URL", "https://supabase.com"),
        cache_dir=os.getenv("DOCS_CACHE_DIR", "./data/raw_pages"),
    )
    scraper.scrape_all()