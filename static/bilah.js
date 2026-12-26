// Dijalankan app.py lewat st.html setiap kali halaman berganti. Halaman bergulir di dalam stMain, bukan di window.
(function mulai(halaman) {
  // Skrip ini kadang jalan sebelum React selesai menulis navbar.
  const bilah = document.querySelector(".bilah");
  if (!bilah) return void requestAnimationFrame(() => mulai(halaman));

  // Streamlit bisa menjalankan skrip ini lagi, jadi pendengar yang lama dilepas dulu.
  window.hentikanBilah?.abort();
  const henti = (window.hentikanBilah = new AbortController());
  const { signal } = henti;
  document.documentElement.lang = "id";

  const nav = bilah.querySelector("nav");
  const layar = bilah.closest('[data-testid="stMain"]');
  let antre = false;

  for (const a of bilah.querySelectorAll("a[data-halaman]")) {
    if (a.dataset.halaman === halaman) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  if (window.halamanTerakhir && window.halamanTerakhir !== halaman) layar.scrollTo({ top: 0, behavior: "instant" });
  window.halamanTerakhir = halaman;

  const perbarui = () => {
    antre = false;
    bilah.classList.toggle("melekat", layar.scrollTop > 8);
    const teks = nav.querySelector("[aria-current]")?.firstElementChild;
    if (teks?.offsetWidth) nav.style.setProperty("--garis-x", `${teks.offsetLeft}px`);
    nav.style.setProperty("--garis-lebar", teks?.offsetWidth ?? 0);
  };
  const jadwalkan = () => {
    if (!antre) requestAnimationFrame(perbarui);
    antre = true;
  };

  // Tautan biasa memuat ulang aplikasi dan membuang unggahan. Kliknya diteruskan ke st.page_link yang tersembunyi.
  document.addEventListener("click", (e) => {
    const a = e.target.closest?.("a[data-halaman]");
    if (!a || e.button || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    const rute = document.querySelector(`.st-key-rute_${a.dataset.halaman} a`);
    if (!rute) return;
    e.preventDefault();
    if (a.dataset.halaman === halaman) layar.scrollTo({ top: 0 });
    else rute.click();
  }, { signal });

  layar.addEventListener("scroll", jadwalkan, { passive: true, signal });
  const ukuran = new ResizeObserver(jadwalkan);
  ukuran.observe(nav);
  signal.addEventListener("abort", () => ukuran.disconnect());
  document.fonts.ready.then(jadwalkan);
  jadwalkan();
})(document.currentScript.dataset.halaman);
