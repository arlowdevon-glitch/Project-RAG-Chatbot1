"""
Langkah 6: UI chat Streamlit.

    .\\.venv\\Scripts\\streamlit.exe run app.py

Buka http://localhost:8501. Filter di sidebar langsung menjadi filter
metadata Chroma (bukan sekadar tampilan).
"""

from __future__ import annotations

from collections import Counter

import streamlit as st

from config import DOCS_PATH, READY_DIR, get_embeddings, get_llm, set_chat_model, settings
from load_documents import load_documents, load_records
from rag_chain import answer

st.set_page_config(page_title="Chatbot Wisata Indonesia", page_icon="🏝️", layout="wide")

# model yang lazim dipakai; bebas diganti, cukup ubah daftar ini
MODEL_PRESET = [
    "deepseek-v4-1-flash-1214",
    "gpt-oss-20b",
    "glm-4-7-flash:free",
    "gpt-6-luna",
    "gemini-3-8-flash",
    "claude-haiku-5-5",
]

# ---------------------------------------------------------------------------
# Siapkan pilihan filter dari data (sekali per proses)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def opsi_filter() -> dict:
    recs = load_records(READY_DIR / "records_clean.jsonl")
    provinsi = [p for p, _ in Counter(r["province"] for r in recs).most_common()]
    jenis = [t for t, _ in Counter(r["type"] for r in recs).most_common()]
    populer = ["populer", "sangat_populer", "tersembunyi"]
    pulau = [i for i, _ in Counter(r["island"] for r in recs).most_common()]
    harga = [r["ticket_min"] for r in recs if r["ticket_min"]]
    return {
        "provinsi": provinsi,
        "jenis": jenis,
        "popularity": populer,
        "pulau": pulau,
        "harga_maks": int(max(harga)) if harga else 1_000_000,
        "jumlah": len(recs),
    }


opsi = opsi_filter()


def tes_koneksi() -> tuple[bool, str]:
    try:
        vektor = get_embeddings().embed_query("uji koneksi")
        balasan = get_llm(temperature=0).invoke("Balas satu kata: siap")
        teks = getattr(balasan, "content", str(balasan))
        return True, f"embedding {len(vektor)} dimensi · chat: {teks[:40]}"
    except SystemExit as exc:
        return False, str(exc).strip()
    except Exception as exc:                              # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Sidebar: pengaturan model (API key dibaca dari .env, tidak ditampilkan di UI)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Pengaturan")

    default_model = settings.chat_model
    pilih_model = st.selectbox(
        "Model chat",
        MODEL_PRESET if default_model in MODEL_PRESET else [default_model, *MODEL_PRESET],
        index=0,
        help="Ganti model tidak perlu ingest ulang.",
    )
    set_chat_model(pilih_model)

    if st.button("Tes koneksi", width="stretch", icon=":material/network_check:"):
        ok, pesan = tes_koneksi()
        (st.success if ok else st.error)(pesan)

    st.divider()

# ---------------------------------------------------------------------------
# Sidebar: filter metadata
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Filter destinasi")
    st.caption("Kosongkan kalau tidak ingin membatasi.")

    pilih_provinsi = st.multiselect("Provinsi", opsi["provinsi"])
    pilih_pulau = st.multiselect("Pulau", opsi["pulau"])
    pilih_jenis = st.multiselect("Jenis wisata", opsi["jenis"])
    pilih_popularity = st.multiselect("Popularitas", opsi["popularity"])

    hanya_gratis = st.checkbox("Hanya yang gratis", value=False)
    batas_harga = st.slider(
        "Harga tiket maksimum (Rp)",
        min_value=0,
        max_value=opsi["harga_maks"],
        value=opsi["harga_maks"],
        step=5_000,
        help="Memakai ticket_min (harga termurah) dari data bersih.",
    )
    top_k = st.slider("Jumlah konteks (k)", 2, 8, settings.top_k)

    st.divider()
    st.caption(
        f"{opsi['jumlah']} destinasi · embedding `{settings.embedding_model}`\n\n"
        f"chat `{settings.chat_model}`"
    )
    if st.button("Reset percakapan", width="stretch", icon=":material/restart_alt:"):
        st.session_state.pesan = []
        st.rerun()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🏝️ Chatbot Wisata Indonesia")
st.caption(
    "RAG di atas 146 destinasi hasil cleaning. Jawaban hanya berasal dari data — "
    "kalau informasinya tidak ada, bot akan bilang tidak tahu."
)

if not DOCS_PATH.exists():
    st.error(f"Data tidak ditemukan: {DOCS_PATH}")
    st.stop()

filter_kwargs = {
    "province": pilih_provinsi or None,
    "island": pilih_pulau or None,
    "jenis": pilih_jenis or None,
    "popularity": pilih_popularity or None,
    "gratis": True if hanya_gratis else None,
    "max_price": None if batas_harga >= opsi["harga_maks"] else batas_harga,
}

# ---------------------------------------------------------------------------
# Riwayat percakapan
# ---------------------------------------------------------------------------
if "pesan" not in st.session_state:
    st.session_state.pesan = []

for pesan in st.session_state.pesan:
    with st.chat_message(pesan["role"]):
        st.markdown(pesan["content"])
        if pesan.get("sumber"):
            with st.expander(f"Sumber ({len(pesan['sumber'])} dokumen)"):
                for s in pesan["sumber"]:
                    st.markdown(
                        f"**[{s['doc_id']}] {s['destination']}** — {s['province']} · "
                        f"{s['type']} · tiket {s['ticket_label']} · terbaik {s['best_time_label']}"
                    )
                    st.caption(s["cuplikan"])

if not settings.api_key:
    st.error(
        "Isi `KENARI_API_KEY=kn-...` di file `.env`, lalu jalankan ulang aplikasi.",
        icon=":material/key_off:",
        title="API key belum ada",
    )
    st.stop()

# --- index dibangun dari dalam aplikasi kalau masih kosong ------------------
from vectorstore import build_index, get_vectorstore, jumlah_dokumen  # noqa: E402

jumlah_index = jumlah_dokumen(get_vectorstore())
if jumlah_index == 0:
    st.warning("Index vektor belum dibangun (0 dokumen).")
    if st.button("Bangun index sekarang (146 destinasi)"):
        with st.spinner("Meng-embedding 146 dokumen ke Chroma..."):
            build_index(load_documents())
        st.success("Index selesai dibangun.")
        st.rerun()
    st.caption("Butuh sekali jalan saja. Biaya embedding ≈ Rp12 dengan `text-embedding-3-small`.")
    st.stop()

pertanyaan = st.chat_input("Tanya sesuatu, misal: pantai gratis di Bali yang masih sepi")

if pertanyaan:
    st.session_state.pesan.append({"role": "user", "content": pertanyaan})
    with st.chat_message("user"):
        st.markdown(pertanyaan)

    with st.chat_message("assistant"):
        with st.spinner("Mencari destinasi yang relevan..."):
            try:
                hasil = answer(pertanyaan, k=top_k, **filter_kwargs)
            except SystemExit as exc:
                st.error(str(exc))
                st.stop()
            except Exception as exc:                      # noqa: BLE001
                st.error(f"Gagal memanggil model: {type(exc).__name__}: {exc}")
                st.stop()

        st.markdown(hasil["answer"])
        sumber = [
            {
                "doc_id": d.metadata["doc_id"],
                "destination": d.metadata["destination"],
                "province": d.metadata["province"],
                "type": d.metadata["type"],
                "ticket_label": d.metadata["ticket_label"],
                "best_time_label": d.metadata["best_time_label"],
                "cuplikan": d.page_content[:260] + "...",
            }
            for d in hasil["docs"]
        ]
        if sumber:
            with st.expander(f"Sumber ({len(sumber)} dokumen)"):
                for s in sumber:
                    st.markdown(
                        f"**[{s['doc_id']}] {s['destination']}** — {s['province']} · "
                        f"{s['type']} · tiket {s['ticket_label']} · terbaik {s['best_time_label']}"
                    )
                    st.caption(s["cuplikan"])

    st.session_state.pesan.append(
        {"role": "assistant", "content": hasil["answer"], "sumber": sumber}
    )
