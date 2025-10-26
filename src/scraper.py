from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time

# === Configuration Selenium ===
options = Options()
options.headless = True
options.add_argument("--window-size=1920,1080")
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")
options.add_argument("--disable-gpu")
options.binary_location = "/usr/bin/chromium-browser"

service = Service("/usr/bin/chromedriver")
driver = webdriver.Chrome(service=service, options=options)

# === Paramètres ===
BASE_URL = "https://www.aece-group.com/"
MAX_PAGES = 50  # ← change ici le nombre maximum de pages à visiter
OUTPUT_FILE = "elan_bearnais.txt"

# === Initialisation ===
visited = set()
to_visit = [BASE_URL]
page_count = 0

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    try:
        while to_visit and page_count < MAX_PAGES:
            url = to_visit.pop(0)
            if url in visited:
                continue
            visited.add(url)

            try:
                driver.get(url)
                # Attendre qu’un élément principal du site soit présent
                WebDriverWait(driver, 5).until(
                    EC.presence_of_element_located((By.TAG_NAME, "body"))
                )
            except Exception:
                print(f"[!] Timeout sur {url}")
                continue

            soup = BeautifulSoup(driver.page_source, "html.parser")
            page_text = soup.get_text(separator="\n", strip=True)

            f.write(f"\n\n=== URL: {url} ===\n\n")
            f.write(page_text)
            f.write("\n\n--- PAGE END ---\n")

            page_count += 1
            print(f"[{page_count}/{MAX_PAGES}] Scrapé : {url}")

            # --- Extraire les liens internes ---
            for a in soup.find_all("a", href=True):
                link = urljoin(BASE_URL, a['href'])
                if urlparse(link).netloc == urlparse(BASE_URL).netloc:
                    if link not in visited and link not in to_visit:
                        to_visit.append(link)

    finally:
        driver.quit()

print(f"\n✅ Terminé ! {page_count} pages sauvegardées dans '{OUTPUT_FILE}'")
