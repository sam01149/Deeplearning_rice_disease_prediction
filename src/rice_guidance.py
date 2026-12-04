"""Panduan pengamatan lapangan dan rujukan untuk setiap kelas model."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Guidance:
    label: str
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
        sign="Tepi atau ujung daun menguning, lalu bagian yang terdampak mengering.",
        cause="Bakteri",
        cause_note="Amati apakah perubahan warna bermula dari tepi atau ujung daun.",
        steps=(
            "Periksa daun di beberapa rumpun dan catat lokasi gejala.",
            "Foto daun dari ujung sampai pangkal agar panjang bagian yang mengering terlihat.",
        ),
        escalate="daun makin banyak mengering atau gejala terlihat di lebih banyak rumpun.",
        source_name="Hawar daun bakteri · RRDI",
        source_url="https://doa.gov.lk/rrdi_ricediseases_bacterialleafblight/",
    ),
    "Brown Spot": Guidance(
        label="Bercak cokelat",
        sign="Bercak cokelat bulat sampai lonjong yang tersebar di helai daun.",
        cause="Jamur",
        cause_note="Bercak yang lebih besar bisa bertepi cokelat gelap dan berpusat kelabu.",
        steps=(
            "Foto bercak dari dekat dan catat rumpun yang bergejala.",
            "Saat memeriksa kembali, bandingkan jumlah dan ukuran bercak.",
        ),
        escalate="bercak bertambah banyak atau mulai terlihat di malai.",
        source_name="Bercak cokelat · Texas A&M AgriLife",
        source_url="https://plantdiseasehandbook.tamu.edu/food-crops/cereal-crops/rice/",
    ),
    "Healthy Rice Leaf": Guidance(
        label="Daun sehat",
        sign="Daun tampak hijau merata dan tidak menunjukkan bercak atau bagian yang mengering.",
        cause="Kelas daun sehat",
        cause_note="Amati juga rumpun lain untuk mengetahui kondisi petakan.",
        steps=(
            "Periksa rumpun di beberapa titik petakan.",
            "Jika muncul bercak atau daun mengering, ambil foto daun yang bergejala.",
        ),
        escalate="muncul bercak baru, daun mengering, atau pertumbuhan tanaman tidak rata.",
        source_name="Pengamatan gejala di lapangan · RRDI",
        source_url="https://doa.gov.lk/rrdi_ricediseases_diagnose_fieldsymptomsandpatterns/",
    ),
    "Leaf Blast": Guidance(
        label="Blas daun",
        sign="Bercak seperti perahu: ujung runcing, tengah kelabu, tepi cokelat.",
        cause="Jamur",
        cause_note="Blas dapat terlihat pada daun dan juga bagian tanaman seperti tangkai malai.",
        steps=(
            "Periksa daun di beberapa titik petakan dan catat lokasi bercak.",
            "Jika malai sudah muncul, periksa apakah ada perubahan warna di pangkalnya.",
        ),
        escalate="bercak muncul di tangkai malai atau meluas ke rumpun lain.",
        source_name="Blas padi · University of California IPM",
        source_url="https://ipm.ucanr.edu/agriculture/rice/rice-blast/",
    ),
    "Leaf scald": Guidance(
        label="Hawar daun (leaf scald)",
        sign="Ujung dan tepi daun bergaris cokelat muda dan tua, seperti bekas tersiram air panas.",
        cause="Jamur",
        cause_note="Bagian yang bergejala dapat mengering dan berubah warna seperti jerami.",
        steps=(
            "Foto pola pada ujung atau tepi daun.",
            "Saat memeriksa kembali, amati apakah bagian yang berubah warna makin luas.",
        ),
        escalate="bercak meluas atau gejala serupa muncul di beberapa rumpun lain.",
        source_name="Leaf scald · RRDI",
        source_url="https://doa.gov.lk/rrdi_ricediseases_leafscald/",
    ),
    "Sheath Blight": Guidance(
        label="Hawar pelepah",
        sign="Bercak basah lonjong di pelepah bawah, dekat permukaan air.",
        cause="Jamur",
        cause_note="Bercak bisa meluas dari pelepah bawah ke bagian tanaman yang lebih tinggi.",
        steps=(
            "Periksa pelepah bawah di beberapa rumpun.",
            "Foto pelepah yang bergejala dan amati apakah bercak sudah terlihat lebih tinggi.",
        ),
        escalate="bercak naik ke pelepah atas atau daun mulai mengering.",
        source_name="Hawar pelepah · RRDI",
        source_url="https://doa.gov.lk/rrdi_ricediseases_sheathblight/",
    ),
}
