"""
Knowledge-Based System — Modul 1 (skin type) & Modul 2 (severity).

Redesigned per dosbing-approved architecture: 12-rule combined system
replaced by two INDEPENDENT modules. Output is limited to non-
pharmacological basic skincare (cleanser/moisturizer/sunscreen) plus
education/referral framing — no prescription-adjacent actives
(Adapalene, Benzoyl Peroxide, etc.), per dermatologist input.

*** DRAFT NOTICE ***
The exact rule wording below (ST-01..03, SV-01..04) was NOT pulled from
a finalized thesis table — it's reconstructed from the KBS-redesign
decisions on file (module split, non-pharmacological scope, tiered
referral). Cross-check this against your actual Tabel KBS / 3.6.3
validation draft before treating it as final — wording, product
categories, and referral thresholds are exactly the kind of thing an
examiner will probe.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Modul 1 — Skin Type (ST-01 .. ST-03)
# Binary classifier output: "Dry" | "Oily"
# ---------------------------------------------------------------------------

SKIN_TYPE_RULES = {
    "Oily": {
        "rule_id": "ST-01",
        "cleanser": "Gel-based facial wash, oil-free, mengandung salicylic acid ringan untuk membantu mengontrol minyak berlebih.",
        "moisturizer": "Pelembap ringan berbasis gel/water-based, berlabel non-comedogenic dan oil-free.",
        "sunscreen": "Sunscreen oil-free dengan finish matte, SPF 30 ke atas, non-comedogenic.",
        "avoid": [
            "Produk berbahan dasar minyak berat (mineral oil, coconut oil)",
            "Krim oklusif/terlalu kaya yang dapat menyumbat pori",
        ],
    },
    "Dry": {
        "rule_id": "ST-02",
        "cleanser": "Cleanser krim/hidrasi, non-foaming, hindari kandungan sulfat yang menghilangkan minyak alami kulit.",
        "moisturizer": "Pelembap kaya dengan ceramide dan/atau hyaluronic acid untuk membantu memperbaiki skin barrier.",
        "sunscreen": "Sunscreen berbasis krim dengan kandungan pelembap tambahan, SPF 30 ke atas.",
        "avoid": [
            "Toner/astringent berbahan dasar alkohol",
            "Eksfoliasi berlebihan (fisik maupun kimiawi)",
        ],
    },
}

SKIN_TYPE_GENERAL_NOTE = {
    "rule_id": "ST-03",
    "text": (
        "Terlepas dari jenis kulit, penggunaan sunscreen setiap hari dan "
        "konsistensi rutinitas dasar (cleanser–moisturizer–sunscreen) adalah "
        "faktor yang paling berpengaruh terhadap perbaikan kondisi kulit "
        "jangka panjang."
    ),
}


# ---------------------------------------------------------------------------
# Modul 2 — Severity (SV-01 .. SV-04)
# 4-class classifier output, Hayashi-derived grading
# ---------------------------------------------------------------------------

SEVERITY_RULES = {
    "Ringan": {
        "rule_id": "SV-01",
        "framing": "Tingkat keparahan ringan — umumnya dapat dikelola dengan rutinitas basic skincare yang konsisten.",
        "education": (
            "Jerawat ringan biasanya berupa komedo dan papula dalam jumlah kecil. "
            "Konsistensi rutinitas dan menghindari memencet jerawat adalah kunci utama."
        ),
        "consultation": "Konsultasi ke dokter kulit tidak mendesak, namun disarankan bila tidak ada perbaikan dalam 6–8 minggu.",
        "urgency": "low",
    },
    "Sedang": {
        "rule_id": "SV-02",
        "framing": "Tingkat keparahan sedang — rutinitas basic skincare tetap penting, namun pantau perkembangannya lebih cermat.",
        "education": (
            "Jumlah papula/pustula lebih banyak dan berisiko meninggalkan bekas. "
            "Hindari eksfoliasi agresif yang dapat memperparah peradangan."
        ),
        "consultation": "Disarankan konsultasi ke dokter kulit apabila tidak membaik dalam 4–6 minggu, atau lebih cepat bila muncul tanda peradangan meluas.",
        "urgency": "medium",
    },
    "Parah": {
        "rule_id": "SV-03",
        "framing": "Tingkat keparahan parah — basic skincare berfungsi sebagai pendukung, bukan pengganti penanganan medis.",
        "education": (
            "Pada tingkat ini risiko jaringan parut (scarring) meningkat signifikan. "
            "Hindari penggunaan bahan aktif tanpa pengawasan dokter."
        ),
        "consultation": "Sangat disarankan untuk segera berkonsultasi ke dokter kulit guna penanganan lebih lanjut.",
        "urgency": "high",
    },
    "Sangat Parah": {
        "rule_id": "SV-04",
        "framing": "Tingkat keparahan sangat parah — kondisi ini berada di luar cakupan basic skincare mandiri.",
        "education": (
            "Kondisi pada tingkat ini berisiko tinggi terhadap jaringan parut permanen dan "
            "dapat berdampak pada kesejahteraan psikologis. Penanganan medis profesional diperlukan."
        ),
        "consultation": "Segera konsultasikan ke dokter kulit / dermatolog sesegera mungkin.",
        "urgency": "urgent",
    },
}

DISCLAIMER = (
    "Rekomendasi ini bersifat edukatif dan dihasilkan oleh sistem berbasis AI, "
    "serta tidak menggantikan diagnosis atau penanganan dari dokter kulit. "
    "Segera konsultasikan ke dokter kulit apabila kondisi tidak membaik atau memburuk."
)


def get_recommendation(severity_label: str, skin_type_label: str) -> dict:
    """Runs both KBS modules independently and combines their output for display.
    Mirrors the two-module architecture: severity and skin type never interact
    inside a single combined rule (that's exactly what the redesign removed).
    """
    if skin_type_label not in SKIN_TYPE_RULES:
        raise ValueError(f"Unknown skin type label: {skin_type_label}")
    if severity_label not in SEVERITY_RULES:
        raise ValueError(f"Unknown severity label: {severity_label}")

    skin_rule = SKIN_TYPE_RULES[skin_type_label]
    severity_rule = SEVERITY_RULES[severity_label]

    return {
        "skin_type": {
            "label": skin_type_label,
            "rule_id": skin_rule["rule_id"],
            "routine": {
                "pagi": [skin_rule["cleanser"], skin_rule["moisturizer"], skin_rule["sunscreen"]],
                "malam": [skin_rule["cleanser"], skin_rule["moisturizer"]],
            },
            "avoid": skin_rule["avoid"],
            "general_note": SKIN_TYPE_GENERAL_NOTE["text"],
        },
        "severity": {
            "label": severity_label,
            "rule_id": severity_rule["rule_id"],
            "framing": severity_rule["framing"],
            "education": severity_rule["education"],
            "consultation": severity_rule["consultation"],
            "urgency": severity_rule["urgency"],
        },
        "disclaimer": DISCLAIMER,
    }
