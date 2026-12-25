// Dijalankan app.py lewat st.html. Halaman bergulir di dalam stMain, bukan di window.
(() => {
  // Streamlit bisa menjalankan skrip ini lagi, jadi pendengar yang lama dilepas dulu.
  window.hentikanBilah?.abort();
  const henti = (window.hentikanBilah = new AbortController());

  const bilah = document.querySelector(".bilah");
  const nav = bilah.querySelector("nav");
  const tautan = [...nav.querySelectorAll("a")];
  const layar = bilah.closest('[data-testid="stMain"]');
  let antre = false;

  const perbarui = () => {
    antre = false;
    bilah.classList.toggle("melekat", layar.scrollTop > 8);

    const batas = layar.clientHeight * 0.4;
    const aktif = tautan.filter((a) => document.querySelector(a.hash)?.getBoundingClientRect().top < batas).at(-1);
    for (const a of tautan) {
      if (a === aktif) a.setAttribute("aria-current", "true");
      else a.removeAttribute("aria-current");
    }
    const teks = aktif?.firstElementChild;
    if (teks) nav.style.setProperty("--garis-x", `${teks.offsetLeft}px`);
    nav.style.setProperty("--garis-lebar", teks ? teks.offsetWidth : 0);
  };
  const jadwalkan = () => {
    if (!antre) requestAnimationFrame(perbarui);
    antre = true;
  };

  layar.addEventListener("scroll", jadwalkan, { passive: true, signal: henti.signal });
  // Tinggi halaman juga berubah tanpa gulir, misalnya saat hasil muncul atau lipatan dibuka.
  const ukuran = new ResizeObserver(jadwalkan);
  ukuran.observe(layar);
  ukuran.observe(bilah.closest(".st-key-halaman"));
  henti.signal.addEventListener("abort", () => ukuran.disconnect());
  document.fonts.ready.then(jadwalkan);
  jadwalkan();
})();
