"""Initial field observations for each supported class and their sources.

Setiap kelas berisi: tingkat urgensi, ciri yang terlihat pada foto, penyebab
(bakteri/jamur/bukan penyakit), langkah yang bisa dilakukan hari ini, tanda
untuk menemui petugas pertanian, dan satu rujukan. Dosis dan bahan aktif sengaja
tidak dicantumkan; itu urusan petugas pertanian dan label produk.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Guidance:
    label: str
    urgency: str
    sign: str
    cause: str
    cause_note: str
    steps: tuple[str, ...]
    escalate: str
    source_name: str
    source_url: str


GUIDANCE = {
    "Bacterial Leaf Blight": Guidance(
        label="Hawar daun bakteri",
        urgency="Perlu ditangani 1–2 hari ini",
        sign="Daun menguning mulai dari ujung lalu mengering seperti tersapu ke bawah.",
        cause="Bakteri",
        cause_note="Fungisida tidak menolong. Tahan dulu pembelian obat sampai petugas pertanian memastikan.",
        steps=(
            "Potong daun yang sudah parah, lalu bawa keluar petakan; jangan ditinggal di pematang.",
            "Kurangi genangan: buang air yang menggenang dan biarkan tanah sedikit kering.",
            "Tunda pupuk nitrogen susulan sampai gejala tidak lagi meluas.",
            "Jangan mengambil bibit dari petakan yang bergejala.",
        ),
        escalate=(
            "gejala meluas ke rumpun sebelah dalam 2–3 hari, atau lebih dari "
            "seperempat daun mengering."
        ),
        source_name="PhilRice",
        source_url="https://dbmp.philrice.gov.ph/CPD/BLB/BLB.html",
    ),
    "Brown Spot": Guidance(
        label="Bercak cokelat",
        urgency="Pantau 3–5 hari, belum perlu panik",
        sign="Bercak cokelat bulat sampai lonjong yang tersebar di helai daun.",
        cause="Jamur",
        cause_note="Sering muncul saat tanaman kurang pupuk atau kondisi air tidak stabil.",
        steps=(
            "Hitung daun berbercak pada 10 rumpun supaya bisa dibandingkan beberapa hari lagi.",
            "Cek pemupukan; tanaman kurus dan kekurangan kalium lebih mudah terserang.",
            "Jaga air tetap cukup, hindari tanah kering lalu tergenang bergantian.",
        ),
        escalate="bercak bertambah cepat atau mulai muncul di malai; bawa contoh daun ke petugas pertanian.",
        source_name="Tamil Nadu Agricultural University",
        source_url="https://agritech.tnau.ac.in/expert_system/paddy/cpdisbrownspot.html",
    ),
    "Healthy Rice Leaf": Guidance(
        label="Daun sehat",
        urgency="Tidak perlu tindakan",
        sign="Tidak terlihat bercak atau daun menguning pada foto ini.",
        cause="Bukan penyakit",
        cause_note="Tidak perlu obat atau semprotan untuk foto ini.",
        steps=(
            "Periksa 5–10 rumpun di titik berbeda, dua kali seminggu.",
            "Unggah foto baru jika muncul bercak, daun mengering, atau tanaman kerdil.",
        ),
        escalate="muncul bercak baru, daun mengering, atau pertumbuhan tanaman tidak rata.",
        source_name="Department of Agriculture Sri Lanka",
        source_url="https://doa.gov.lk/rrdi_ricediseases_diagnose_fieldsymptomsandpatterns/",
    ),
    "Leaf Blast": Guidance(
        label="Blas daun",
        urgency="Perlu ditangani 1–2 hari ini",
        sign="Bercak seperti perahu: ujung runcing, tengah kelabu, tepi cokelat.",
        cause="Jamur",
        cause_note=(
            "Penyakit ini sering perlu fungisida; bahan aktif dan dosis ikuti "
            "anjuran petugas pertanian atau label."
        ),
        steps=(
            "Tandai rumpun bergejala dengan patok agar mudah dipantau.",
            "Hindari pupuk nitrogen berlebih dan jangan menabur pupuk saat daun masih basah.",
            "Jangan berpindah petakan saat daun basah untuk menekan penyebaran.",
        ),
        escalate="bercak muncul di tangkai malai atau meluas ke rumpun lain.",
        source_name="University of California IPM",
        source_url="https://ipm.ucanr.edu/agriculture/rice/rice-blast/",
    ),
    "Leaf scald": Guidance(
        label="Hawar daun (leaf scald)",
        urgency="Pantau 2–3 hari",
        sign="Ujung dan tepi daun bergaris cokelat muda dan tua, seperti bekas tersiram air panas.",
        cause="Jamur",
        cause_note="Biasanya ringan; penanganan dengan obat jarang diperlukan.",
        steps=(
            "Potong daun yang rusak berat dan bawa keluar petakan.",
            "Kurangi genangan dan tunda pupuk nitrogen berlebih.",
            "Catat apakah garis melebar ke bawah setelah 2–3 hari.",
        ),
        escalate="garis melebar cepat ke bawah daun atau muncul di banyak rumpun.",
        source_name="Department of Agriculture Sri Lanka",
        source_url="https://doa.gov.lk/rrdi_ricediseases_leafscald/",
    ),
    "Sheath Blight": Guidance(
        label="Hawar pelepah",
        urgency="Perlu ditangani 1–2 hari ini",
        sign="Bercak basah lonjong di pelepah bawah, dekat permukaan air.",
        cause="Jamur",
        cause_note="Jamur bertahan di sisa jerami, jadi kebersihan petakan ikut menentukan.",
        steps=(
            "Periksa pelepah bawah 10 rumpun dan catat berapa yang bergejala.",
            "Turunkan genangan agar pelepah tidak lembap terus-menerus.",
            "Bersihkan sisa jerami dan rumput tinggi di pematang.",
        ),
        escalate="bercak naik ke pelepah atas atau daun mulai mengering.",
        source_name="University of Missouri Extension",
        source_url="https://extension.missouri.edu/publications/mp646",
    ),
}
