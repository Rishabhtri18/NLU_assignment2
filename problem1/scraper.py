import re
import time
import logging
from pathlib import Path
from urllib.parse import urljoin, urlparse
from collections import deque

from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.common.exceptions import TimeoutException, WebDriverException
from webdriver_manager.chrome import ChromeDriverManager

Path("data/raw").mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("data/raw/scraper.log", mode="w", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# Sections to scrape. Each has seed URLs and URL keywords that keep BFS
# from wandering into unrelated parts of the site.
SECTIONS = [
    {
        "name": "departments",
        "seeds": [
            "https://iitj.ac.in/m/Index/main-departments?lg=en",
            "https://iitj.ac.in/m/Index/main-centers?lg=en",
            "https://iitj.ac.in/m/Index/main-schools?lg=en",
            "https://iitj.ac.in/m/Index/main-idrps-idrcs?lg=en",
            "https://iitj.ac.in/es/en/engineering-science",
        ],
        "keywords": [
            "department", "dept", "center", "centre", "school",
            "idrp", "idrc", "engineering-science", "electrical-engineering",
            "computer-science", "mechanical", "chemical", "physics",
            "mathematics", "bioscience", "humanities",
        ],
        "max_pages": 35,
    },
    {
        "name": "academic_programs",
        "seeds": [
            "https://iitj.ac.in/m/Index/main-programs?lg=en",
            "https://iitj.ac.in/admission-postgraduate-programs/en/Admission-to-Postgraduate-Programs",
            "https://iitj.ac.in/main/en/admission-links",
            "https://iitj.ac.in/itep/en/admissions",
            "https://iitj.ac.in/office-of-executive-education/en/office-of-executive-education",
        ],
        "keywords": [
            "program", "programme", "admission", "btech", "mtech",
            "phd", "msc", "bsc", "pgd", "postgraduate", "undergraduate",
            "executive-education", "itep", "integrated",
        ],
        "max_pages": 28,
    },
    {
        "name": "academic_regulations",
        "seeds": [
            "https://iitj.ac.in/institute-repository/en/nirf",
            "https://iitj.ac.in/main/en/important-links",
            "https://iitj.ac.in/Institute-Repository/en/Institute-Repository",
            "https://iitj.ac.in/main/en/acts-statutes",
            "https://iitj.ac.in/main/en/vigilance-policy",
        ],
        "keywords": [
            "regulation", "rules", "ordinance", "statute", "policy",
            "institute-repository", "repository", "nirf", "document",
            "circular", "important-links", "acts", "vigilance", "house-allotment",
        ],
        "max_pages": 22,
    },
    {
        "name": "faculty_profiles",
        "seeds": [
            "https://iitj.ac.in/main/en/faculty-members",
            "https://iitj.ac.in/main/en/adjunct-faculty-members",
            "https://iitj.ac.in/main/en/visiting-faculty-members",
            "https://iitj.ac.in/main/en/scholars-in-residence",
            "https://iitj.ac.in/faculty-positions/en/faculty-positions",
        ],
        "keywords": [
            "faculty", "professor", "staff", "scholar", "adjunct",
            "visiting", "member", "applicant", "qualifications", "pay",
        ],
        "max_pages": 32,
    },
    {
        "name": "research",
        "seeds": [
            "https://iitj.ac.in/aiot-fab-facility/en/aiot-fab-facility",
            "https://iitj.ac.in/crf/en/crf",
            "https://iitj.ac.in/dia/en/dia",
            "https://iitj.ac.in/electrical-engineering/en/Research-Highlights?dsl=2&dslID=45070ea5-4bdc-4e1f-a594-bb7c6cafa195",
            "https://iitj.ac.in/m/Index/company-oversight?lg=en",
            "https://iitj.ac.in/crf/en/publications",
        ],
        "keywords": [
            "research", "lab", "laboratory", "project", "publication",
            "highlight", "facility", "crf", "aiot", "dia", "center",
            "centre", "innovation", "instruments", "booking",
        ],
        "max_pages": 28,
    },
    {
        "name": "announcements_newsletters",
        "seeds": [
            "https://iitj.ac.in/main/en/all-announcement",
            "https://iitj.ac.in/main/en/news",
            "https://iitj.ac.in/main/en/events",
            "https://iitj.ac.in/institute-repository/en/Newsletter",
            "https://iitj.ac.in/institute-repository/en/Vanguard-Lectures",
        ],
        "keywords": [
            "announcement", "news", "event", "notice", "circular",
            "newsletter", "highlight", "press", "vanguard",
        ],
        "max_pages": 28,
    },
    {
        "name": "course_syllabus",
        "seeds": [
            "https://iitj.ac.in/office-of-executive-education/en/Program-Portfolio",
            "https://iitj.ac.in/admission-postgraduate-programs/en/shortlisting-criteria-and-syllabus-for-written-test-interview",
            "https://iitj.ac.in/itep/en/admissions",
            "https://iitj.ac.in/es/en/engineering-science",
        ],
        "keywords": [
            "syllabus", "curriculum", "course", "subject", "elective",
            "core", "credit", "portfolio", "program", "shortlisting",
        ],
        "max_pages": 20,
    },
]

DOMAIN       = "iitj.ac.in"
JS_WAIT      = 8
EXTRA_SLEEP  = 1.5
PAGE_DELAY   = 1.2
MIN_CHARS    = 200

SKIP_EXT = {
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".zip", ".rar",
    ".mp4", ".mp3", ".ico", ".woff", ".woff2", ".css", ".js",
}

SKIP_IF_CONTAINS = [
    "RedirectToLoginPage", "/feedback", "/Search?", "/login",
    "intranet", "correspondence", "/AtoZ", "PageImages",
    "Recruitment", "swc.iitj", "alumni.iitj",
    "Corrigendum", "Extension-Notice", "AdvNum",
]


def create_driver():
    opts = Options()
    opts.add_argument("--headless")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--window-size=1920,1080")
    opts.add_argument("--log-level=3")
    opts.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    )
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    opts.add_experimental_option("useAutomationExtension", False)
    service = Service(ChromeDriverManager().install())
    driver  = webdriver.Chrome(service=service, options=opts)
    driver.set_page_load_timeout(30)
    return driver


def is_english(line):
    if not line.strip():
        return False
    non_ascii = sum(1 for c in line if ord(c) > 127)
    return (non_ascii / max(len(line), 1)) < 0.40


def extract_text(html):
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header",
                     "footer", "noscript", "iframe", "button"]):
        tag.decompose()
    raw   = soup.get_text(separator="\n")
    lines = []
    for line in raw.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 20:
            continue
        if not is_english(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def extract_links(html, current_url, visited, keywords):
    soup  = BeautifulSoup(html, "lxml")
    found = []
    seen  = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith("javascript:") or href.startswith("mailto:"):
            continue
        full = urljoin(current_url, href).split("#")[0].rstrip("/")
        if not full.startswith("http"):
            continue
        if DOMAIN not in urlparse(full).netloc:
            continue
        if full in visited or full in seen:
            continue
        if any(urlparse(full).path.lower().endswith(e) for e in SKIP_EXT):
            continue
        if any(p in full for p in SKIP_IF_CONTAINS):
            continue
        seen.add(full)
        found.append(full)

    matching = [u for u in found if any(k in u.lower() for k in keywords)]
    return matching if matching else found


def fetch_page(driver, url):
    try:
        driver.get(url)
        try:
            WebDriverWait(driver, JS_WAIT).until(
                lambda d: len(d.find_element(By.TAG_NAME, "body").text.strip()) > 100
            )
        except TimeoutException:
            log.warning("  JS timeout on %s", url)
        time.sleep(EXTRA_SLEEP)
        return driver.page_source
    except WebDriverException as e:
        log.error("  Browser error: %s", str(e)[:80])
        return ""


def scrape_section(driver, section, global_visited, counter):
    name     = section["name"]
    seeds    = section["seeds"]
    keywords = section["keywords"]
    max_pg   = section["max_pages"]

    queue = deque([(s.rstrip("/"), 0) for s in seeds])
    saved = 0
    results = []

    log.info("--- %s (max=%d) ---", name.upper(), max_pg)

    while queue and saved < max_pg:
        url, depth = queue.popleft()
        if url in global_visited:
            continue
        global_visited.add(url)

        log.info("[%s d=%d saved=%d]  %s", name, depth, saved, url)
        time.sleep(PAGE_DELAY)

        html = fetch_page(driver, url)
        if not html:
            continue

        if depth < 2:
            for lnk in extract_links(html, url, global_visited, keywords):
                if lnk not in global_visited:
                    queue.append((lnk, depth + 1))

        text = extract_text(html)
        if len(text) < MIN_CHARS:
            log.warning("  %d chars — skipping", len(text))
            continue

        counter[0] += 1
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", urlparse(url).path).strip("_")[:45]
        fname = f"{counter[0]:03d}_{name}_{slug}.txt"
        with open(Path("data/raw") / fname, "w", encoding="utf-8") as fh:
            fh.write(f"### SOURCE: {url} ###\n\n")
            fh.write(text)
            fh.write("\n\n")

        log.info("  saved: %s (%d chars)", fname, len(text))
        results.append((url, len(text)))
        saved += 1

    log.info("%s done: %d pages", name, saved)
    return results


def run():
    log.info("Starting Chrome ...")
    driver = create_driver()
    log.info("Ready.")

    global_visited = set()
    counter        = [0]
    all_results    = []

    try:
        for section in SECTIONS:
            results = scrape_section(driver, section, global_visited, counter)
            all_results.extend([(r[0], section["name"], r[1]) for r in results])
    finally:
        driver.quit()

    print(f"\nDone. {counter[0]} files written to data/raw/")
    total_chars = sum(r[2] for r in all_results)
    print(f"Total chars: {total_chars:,}")


if __name__ == "__main__":
    run()
