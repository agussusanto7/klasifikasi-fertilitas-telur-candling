"""Buka aplikasi di Streamlit Community Cloud dengan browser, dan bangunkan bila sedang tertidur.

Dijalankan workflow .github/workflows/bangunkan.yml. Bisa juga dari laptop setelah pip install playwright:

python scripts/bangunkan.py https://klasifikasi-fertilitas-telur-candling.streamlit.app/
"""
import sys
import time

from playwright.sync_api import sync_playwright

TOMBOL_BANGUN = "Yes, get this app back up"
# Aplikasi yang baru dibangunkan dinyalakan ulang dan memuat TensorFlow dulu, jadi bisa beberapa menit.
BATAS_DETIK = 600


def main(url):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(url, wait_until="domcontentloaded", timeout=120_000)
        mulai = time.monotonic()
        while time.monotonic() - mulai < BATAS_DETIK:
            page.wait_for_timeout(5_000)
            tombol = page.get_by_role("button", name=TOMBOL_BANGUN)
            if tombol.count():
                print("Aplikasi tertidur, tombol bangunkan diklik.", flush=True)
                tombol.click()
                continue
            # Isi aplikasi ada di iframe /~/+/. Iframe status Streamlit di halaman yang sama juga punya h1.
            aplikasi = next((f for f in page.frames if "/~/+/" in f.url), None)
            if aplikasi and aplikasi.locator("h1").count():
                print(f"Aplikasi tampil setelah {time.monotonic() - mulai:.0f} detik.", flush=True)
                browser.close()
                return 0
        page.screenshot(path="bangunkan_gagal.png", full_page=True)
        print(f"Aplikasi belum tampil setelah {BATAS_DETIK} detik. Lihat bangunkan_gagal.png.", flush=True)
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
