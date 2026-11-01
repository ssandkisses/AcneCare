"""
Menambah kolom transparansi hybrid ke tabel `analyses` (SQLite) TANPA menghapus data lama.
Aman dijalankan berulang kali (kolom yang sudah ada dilewati). Database di-backup dulu.

Jalankan dari root project, SAAT SERVER FLASK MATI:
  python tools/migrate_add_yolo_columns.py            # cari file .db otomatis
  python tools/migrate_add_yolo_columns.py --db "C:\\path\\ke\\file.db"
"""
import argparse
import os
import shutil
import sqlite3
import sys
import time

NEW_COLUMNS = [
    ("cnn_severity_label", "VARCHAR(30)"),
    ("yolo_corrected", "BOOLEAN NOT NULL DEFAULT 0"),
    ("severity_probs_json", "TEXT"),
]
SKIP_DIRS = {"venv", ".venv", "env", "node_modules", ".git", "__pycache__", "site-packages"}


def has_analyses(path):
    try:
        con = sqlite3.connect(path)
        row = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='analyses'").fetchone()
        con.close()
        return row is not None
    except sqlite3.DatabaseError:
        return False


def find_db(root):
    found = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            if f.lower().endswith((".db", ".sqlite", ".sqlite3")):
                p = os.path.join(d, f)
                if has_analyses(p):
                    found.append(p)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if args.db:
        db_path = args.db
    else:
        cands = find_db(root)
        if len(cands) != 1:
            print("Database dengan tabel 'analyses' ditemukan:", cands or "TIDAK ADA")
            sys.exit("[!] Tentukan manual dengan --db \"PATH\\KE\\FILE.db\"")
        db_path = cands[0]
    if not os.path.exists(db_path) or not has_analyses(db_path):
        sys.exit(f"[!] '{db_path}' bukan database AcneCare (tabel 'analyses' tidak ada).")

    print(f"Database: {db_path}")
    backup = f"{db_path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
    shutil.copy2(db_path, backup)
    print(f"Backup  : {backup}")

    con = sqlite3.connect(db_path)
    existing = {r[1] for r in con.execute("PRAGMA table_info(analyses)")}
    for name, ddl in NEW_COLUMNS:
        if name in existing:
            print(f"  - {name}: sudah ada, dilewati")
        else:
            con.execute(f"ALTER TABLE analyses ADD COLUMN {name} {ddl}")
            print(f"  + {name}: ditambahkan")
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
    con.close()
    print(f"Selesai. Jumlah baris analisis tetap: {n}")


if __name__ == "__main__":
    main()
