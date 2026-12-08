"""Scrape msoe.gr into one Markdown file per saint entry.

Usage (from the project root):
    python -m synax.scrape                                    # whole site
    python -m synax.scrape --only min-ianouarios/ianouariou-17h

Raw HTML is cached under cache/html, so a rerun only fetches what is missing.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Comment
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://msoe.gr"
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "html"
OUT = ROOT / "stages" / "01_scrape" / "output" / "el"
MARK = "✥"  # every saint entry on a day page starts with this sign
SKIP_CLASSES = {"pager", "pagenavcounter"}
TEXT_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote"}

session = requests.Session()
session.headers["User-Agent"] = "synaxaristis-scraper/0.1"
session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])))


def fetch(path, delay=1.0):
    """Return the HTML of a site path, from the cache when present."""
    name = re.sub(r"[^\w.-]+", "_", path.strip("/")) or "index"
    file = CACHE / f"{name}.html"
    if file.exists():
        return file.read_text("utf-8")
    response = session.get(BASE + path, timeout=30)
    response.raise_for_status()
    response.encoding = "utf-8"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(response.text, "utf-8")
    time.sleep(delay)
    return response.text


def soup_of(html):
    # lxml, not html.parser: the site leaves <p> unclosed before block elements
    return BeautifulSoup(html, "lxml")


def body_of(html):
    body = soup_of(html).select_one('[itemprop="articleBody"]')
    if body is None:
        raise ValueError("no articleBody in page")
    return body


def text_of(el):
    """Text of an element; <br> becomes a Markdown hard line break."""
    for br in el.find_all("br"):
        br.replace_with("\x00")
    raw = el.get_text().replace("\xad", "")  # the site hyphenates with soft hyphens
    lines = (" ".join(line.split()) for line in raw.split("\x00"))
    return "  \n".join(line for line in lines if line)


def walk(node):
    """Yield ("p", text) | ("note", title, [texts]) | ("link", label, href)
    | ("img", src, caption) for the content under node, in document order."""
    note_title = None
    for child in node.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, str):
            if child.strip():
                yield ("p", " ".join(child.replace("\xad", "").split()))
            continue
        classes = set(child.get("class") or [])
        if child.name in ("script", "style", "nav", "hr") or classes & SKIP_CLASSES:
            continue
        if "jwts_toggleControlContainer" in classes:
            title = child.select_one(".jwts_toggleControlTitle")
            note_title = text_of(title) if title else None
            continue
        if "jwts_toggleContent" in classes:
            texts = [item[1] for item in walk(child) if item[0] == "p"]
            if texts:
                yield ("note", note_title or "ΣΗΜΕΙΩΣΙΣ", texts)
            continue
        if child.name in ("figure", "img"):
            img = child if child.name == "img" else child.find("img")
            caption = child.find("figcaption") if child.name == "figure" else None
            if img and img.get("src"):
                yield ("img", img["src"], text_of(caption).replace("  \n", " ") if caption else "")
            continue
        if child.name in TEXT_TAGS and not child.find(["p", "div"]):
            for img in child.find_all("img", src=True):
                yield ("img", img["src"], "")
            links = [a for a in child.find_all("a", href=True) if a["href"].startswith("/")]
            labels = [" ".join(a.get_text().split()) for a in links]  # before text_of rewrites <br>
            text = text_of(child)
            # split() on both sides: the site puts stray <br> inside link paragraphs
            if links and text.split() == " ".join(labels).split():
                yield from (("link", label, a["href"]) for label, a in zip(labels, links))
            elif text:
                yield ("p", text)
            continue
        yield from walk(child)


def split_entries(body):
    """Group a day page's items into saint entries, one per MARK paragraph."""
    entries, current = [], None
    for item in walk(body):
        if item[0] == "p" and item[1].startswith(MARK):
            current = {"title": item[1].lstrip(MARK + " "), "items": []}
            entries.append(current)
            continue
        if current is None:  # text before the first MARK, or a page with no MARK at all
            current = {"title": "", "items": []}
            entries.append(current)
        current["items"].append(item)
    return entries


def page_count(body):
    counter = body.select_one(".pagenavcounter")
    match = re.search(r"(\d+)\s*$", counter.get_text().strip()) if counter else None
    return int(match.group(1)) if match else 1


def article_items(path, delay):
    """All items of an article, following its ?start=N pagination."""
    body = body_of(fetch(path, delay))
    pages = page_count(body)
    items = list(walk(body))
    for n in range(1, pages):
        items += walk(body_of(fetch(f"{path}?start={n}", delay)))
    return items


def render(items, images):
    """Markdown for a list of items; images are collected, not rendered."""
    out = []
    for item in items:
        if item[0] == "p":
            out.append(item[1])
        elif item[0] == "note":
            out.append(f"### {item[1]}")
            out.extend(item[2])
        elif item[0] == "img":
            images.append({"src": BASE + item[1], "caption": item[2]})
    return out


def scrape_day(day_path, delay):
    """Write one .md per entry of a day page. Returns (files, characters)."""
    html = fetch(day_path, delay)
    headline = soup_of(html).select_one('h1[itemprop="headline"]')
    section, day = day_path.strip("/").split("/")
    entries = split_entries(body_of(html))
    files = chars = 0
    for order, entry in enumerate(entries, 1):
        images, articles = [], []
        parts = render([i for i in entry["items"] if i[0] != "link"], images)
        for _, label, href in (i for i in entry["items"] if i[0] == "link"):
            if not href.startswith(day_path + "/"):
                continue  # navigation, e.g. the link back to the month
            articles.append({"label": label, "url": BASE + href})
            parts.append(f"## {label}")
            parts += render(article_items(href, delay), images)
        if not parts:
            continue
        title = entry["title"] or (text_of(headline) if headline else day)
        text = "\n\n".join(parts)
        meta = {"title": title, "section": section, "day": day, "order": order,
                "source": BASE + day_path, "articles": articles, "images": images,
                "chars": len(text)}
        front = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in meta.items())
        slug = articles[0]["url"].rsplit("/", 1)[1] if articles else "entry"
        target = OUT / section / day / f"{order:02d}-{slug}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"---\n{front}\n---\n\n# {title}\n\n{text}\n", "utf-8")
        files += 1
        chars += len(text)
    return files, chars


def day_paths(delay):
    """Every day page of the site; the menu on any month page lists them all."""
    links = soup_of(fetch("/min-ianouarios", delay)).find_all("a", href=True)
    pattern = re.compile(r"/(min|periodos)-[\w-]+/[\w-]+")
    return list(dict.fromkeys(a["href"] for a in links if pattern.fullmatch(a["href"])))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", help="one day, e.g. min-ianouarios/ianouariou-17h")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    args = parser.parse_args()
    days = ["/" + args.only.strip("/")] if args.only else day_paths(args.delay)
    files = chars = 0
    failed = []
    for n, day in enumerate(days, 1):
        try:
            f, c = scrape_day(day, args.delay)
        except Exception as error:  # one bad page must not stop a multi-hour run
            failed.append(day)
            print(f"[{n}/{len(days)}] FAILED {day}: {error}", flush=True)
            continue
        files += f
        chars += c
        print(f"[{n}/{len(days)}] {day}: {f} files, {c} chars", flush=True)
    print(f"done: {files} files, {chars} chars, {len(failed)} failed days")
    for day in failed:
        print("failed:", day)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
