"""Initial field observations for each supported class and their sources."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Guidance:
    label: str
    note: str
    source_name: str
    source_url: str


GUIDANCE = {
    "Bacterial Leaf Blight": Guidance(
        "Hawar daun bakteri",
        "Cermati garis kekuningan yang bermula di ujung daun. Foto beberapa daun "
        "bergejala untuk ditunjukkan kepada penyuluh.",
        "PhilRice",
        "https://dbmp.philrice.gov.ph/CPD/BLB/BLB.html",
    ),
    "Brown Spot": Guidance(
        "Bercak cokelat",
        "Cermati bercak cokelat yang bulat atau oval. Catat apakah bercak muncul "
        "pada rumpun lain dan diskusikan kondisi air serta hara dengan penyuluh.",
        "Tamil Nadu Agricultural University",
        "https://agritech.tnau.ac.in/expert_system/paddy/cpdisbrownspot.html",
    ),
    "Healthy Rice Leaf": Guidance(
        "Daun sehat",
        "Lanjutkan pemantauan beberapa rumpun di lokasi berbeda. Ambil foto baru "
        "jika muncul bercak, perubahan warna, atau daun mengering.",
        "Department of Agriculture Sri Lanka",
        "https://doa.gov.lk/rrdi_ricediseases_diagnose_fieldsymptomsandpatterns/",
    ),
    "Leaf Blast": Guidance(
        "Blas daun",
        "Cermati bercak meruncing dengan bagian tengah abu-abu atau putih. Tandai "
        "rumpun yang bergejala untuk diperiksa bersama penyuluh.",
        "University of California IPM",
        "https://ipm.ucanr.edu/agriculture/rice/rice-blast/",
    ),
    "Leaf scald": Guidance(
        "Hawar daun (leaf scald)",
        "Periksa ujung dan tepi daun untuk melihat pita cokelat terang dan gelap. "
        "Dokumentasikan pola bercak pada beberapa daun sebelum berkonsultasi dengan penyuluh.",
        "Department of Agriculture Sri Lanka",
        "https://doa.gov.lk/rrdi_ricediseases_leafscald/",
    ),
    "Sheath Blight": Guidance(
        "Hawar pelepah",
        "Periksa pelepah bawah untuk melihat bercak basah berbentuk lonjong. "
        "Foto pelepah tersebut dan cek rumpun di sekitarnya bersama penyuluh.",
        "University of Missouri Extension",
        "https://extension.missouri.edu/publications/mp646",
    ),
}
