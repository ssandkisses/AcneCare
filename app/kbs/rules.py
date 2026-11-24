"""
Knowledge-Based System — Modul 1 (skin type) & Modul 2 (severity).
Disesuaikan persis dengan Tabel 2.2 dan Tabel 2.3 draf skripsi.
"""
from __future__ import annotations

SKIN_TYPE_RULES = {
    "Oily": {
        "rule_id": "ST-01",
        "cleanser": "Gel/foam, oil-free, bebas alkohol",
        "moisturizer": "Ringan, oil-free, non-komedogenik (idealnya sekaligus ber-SPF 30+)",
        "sunscreen": "Non-komedogenik, berbasis zinc oxide/titanium dioxide, bebas fragrance",
        "avoid": [
            "Produk berbahan dasar minyak (oil-based)",
            "Produk berbahan dasar alkohol (alcohol-based)",
        ],
    },
    "Dry": {
        "rule_id": "ST-02",
        "cleanser": "Lembut, tanpa busa tebal",
        "moisturizer": "Krim/ointment (bukan losion)",
        "sunscreen": "SPF 30+, broad-spectrum",
        "avoid": [
            "Produk mengandung fragrance",
        ],
    },
}

# Dikosongkan total agar teks tambahan di bawah kartu edukasi hilang permanen
SKIN_TYPE_GENERAL_NOTE = {
    "rule_id": "ST-03",
    "text": "",
}

SEVERITY_RULES = {
    "Mild": {
        "rule_id": "SV-01",
        "framing": "Terapkan basic skincare secara rutin untuk membantu menjaga kebersihan dan kesehatan kulit wajah.",
        "education": (
            "1. Hindari menyentuh atau memencet jerawat. Kebiasaan memencet, mengorek, "
            "atau menggaruk jerawat dapat memperburuk kondisi kulit. "
            "2. Bersihkan wajah secara lembut. Cuci wajah dua kali sehari dan setelah berkeringat. "
            "Hindari menggosok wajah terlalu keras agar kulit tidak mengalami iritasi. "
            "3. Pilih produk perawatan yang tepat. Hindari produk berbahan dasar minyak (oil-based) "
            "atau yang bersifat komedogenik karena dapat menyumbat pori-pori."
        ),
        "consultation": (
            "Konsultasi dengan dokter spesialis kulit dapat dipertimbangkan, "
            "terutama bila jerawat tidak kunjung membaik atau mengganggu kenyamanan dan kepercayaan diri. "
            "Segera periksakan ke dokter apabila jerawat bertambah banyak dengan cepat atau muncul benjolan keras atau nyeri."
        ),
        "urgency": "low",
    },
    "Moderate": {
        "rule_id": "SV-02",
        "framing": "Basic skincare membantu menjaga kesehatan kulit, tetapi kondisi kulit tetap perlu dipantau secara berkala.",
        "education": (
            "1. Hindari menyentuh atau memencet jerawat. Kebiasaan memencet, mengorek, "
            "atau menggaruk jerawat dapat memperburuk kondisi kulit. "
            "2. Bersihkan wajah secara lembut. Cuci wajah dua kali sehari dan setelah berkeringat. "
            "Hindari menggosok wajah terlalu keras agar kulit tidak mengalami iritasi. "
            "3. Pilih produk perawatan yang tepat. Hindari produk berbahan dasar minyak (oil-based) "
            "atau yang bersifat komedogenik karena dapat menyumbat pori-pori."
        ),
        "consultation": (
            "Disarankan berkonsultasi dengan dokter spesialis kulit apabila tidak ada perbaikan "
            "setelah perawatan rutin selama beberapa minggu. Segera periksakan ke dokter apabila jerawat "
            "bertambah banyak dengan cepat atau muncul benjolan keras atau nyeri."
        ),
        "urgency": "medium",
    },
    "Severe": {
        "rule_id": "SV-03",
        "framing": "Basic skincare dapat membantu menjaga kondisi kulit, tetapi belum cukup untuk menangani jerawat yang sudah parah.",
        "education": (
            "1. Hindari menyentuh atau memencet jerawat. Kebiasaan memencet, mengorek, "
            "atau menggaruk jerawat dapat memperburuk kondisi kulit. "
            "2. Bersihkan wajah secara lembut. Cuci wajah dua kali sehari dan setelah berkeringat. "
            "Hindari menggosok wajah terlalu keras agar kulit tidak mengalami iritasi. "
            "3. Pilih produk perawatan yang tepat. Hindari produk berbahan dasar minyak (oil-based) "
            "atau yang bersifat komedogenik karena dapat menyumbat pori-pori. "
            "4. Jerawat pada tingkat ini dapat meninggalkan bekas permanen dan risikonya dapat meningkat bila penanganan tertunda."
        ),
        "consultation": (
            "Disarankan untuk berkonsultasi dengan dokter spesialis kulit guna mendapatkan "
            "pemeriksaan dan penanganan yang sesuai dengan kondisi jerawat."
        ),
        "urgency": "high",
    },
    "Very Severe": {
        "rule_id": "SV-04",
        "framing": "Basic skincare hanya berperan sebagai perawatan pendukung dan belum cukup untuk mengatasi jerawat dengan tingkat keparahan sangat tinggi.",
        "education": (
            "1. Hindari menyentuh atau memencet jerawat. Kebiasaan memencet, mengorek, "
            "atau menggaruk jerawat dapat memperburuk kondisi kulit. "
            "2. Bersihkan wajah secara lembut. Cuci wajah dua kali sehari dan setelah berkeringat. "
            "Hindari menggosok wajah terlalu keras agar kulit tidak mengalami iritasi. "
            "3. Pilih produk perawatan yang tepat. Hindari produk berbahan dasar minyak (oil-based) "
            "atau yang bersifat komedogenik karena dapat menyumbat pori-pori. "
            "4. Jerawat dengan tingkat keparahan sangat tinggi berisiko meninggalkan bekas luka permanen "
            "pada kulit, terutama jika tidak mendapatkan penanganan yang tepat."
        ),
        "consultation": (
            "Segera konsultasikan kondisi kulit kepada dokter spesialis kulit "
            "untuk mendapatkan pemeriksaan dan penanganan yang sesuai."
        ),
        "urgency": "critical",
    },
}

SEVERITY_MAPPING = {
    "Mild": "Mild", "Ringan": "Mild",
    "Moderate": "Moderate", "Sedang": "Moderate",
    "Severe": "Severe", "Parah": "Severe",
    "Very Severe": "Very Severe", "Sangat Parah": "Very Severe",
}

SKIN_TYPE_MAPPING = {
    "Oily": "Oily", "Berminyak": "Oily",
    "Dry": "Dry", "Kering": "Dry",
}

DISCLAIMER = (
    "Rekomendasi ini bersifat edukatif dan dihasilkan oleh sistem berbasis AI, "
    "serta tidak menggantikan diagnosis atau penanganan dari dokter spesialis kulit. "
    "Segera konsultasikan ke dokter kulit apabila kondisi tidak membaik atau memburuk."
)


def get_recommendation(severity_label: str, skin_type_label: str) -> dict:
    norm_severity = SEVERITY_MAPPING.get(severity_label, "Mild")
    norm_skin = SKIN_TYPE_MAPPING.get(skin_type_label, "Oily")

    skin_rule = SKIN_TYPE_RULES[norm_skin]
    severity_rule = SEVERITY_RULES[norm_severity]

    return {
        "skin_type": {
            "label": norm_skin,
            "rule_id": skin_rule["rule_id"],
            "routine": {
                "pagi": [
                    f"Cleanser: {skin_rule['cleanser']}",
                    f"Moisturizer: {skin_rule['moisturizer']}",
                    f"Sunscreen: {skin_rule['sunscreen']}"
                ],
                "malam": [
                    f"Cleanser: {skin_rule['cleanser']}",
                    f"Moisturizer: {skin_rule['moisturizer']}"
                ],
            },
            "avoid": skin_rule["avoid"],
            "general_note": SKIN_TYPE_GENERAL_NOTE["text"],
        },
        "severity": {
            "label": norm_severity,
            "rule_id": severity_rule["rule_id"],
            "framing": severity_rule["framing"],
            "education": severity_rule["education"],
            "consultation": severity_rule["consultation"],
            "urgency": severity_rule["urgency"],
        },
        "disclaimer": DISCLAIMER,
    }