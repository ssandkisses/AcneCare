import os
import sqlite3
from flask import Flask

app = Flask("app")
print("instance_path:", app.instance_path)
print("instance_path exists:", os.path.isdir(app.instance_path))

os.makedirs(app.instance_path, exist_ok=True)

path = os.path.join(app.instance_path, "diag_test.db")
print("full db path:", path)
print("path length:", len(path))

try:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (id INTEGER)")
    conn.commit()
    conn.close()
    print("RAW sqlite3.connect(): OK")
except Exception as e:
    print("RAW sqlite3.connect() FAILED:", repr(e))

try:
    from sqlalchemy import create_engine, text
    uri = f"sqlite:///{path}"
    print("sqlalchemy uri:", uri)
    engine = create_engine(uri)
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    print("SQLAlchemy create_engine(): OK")
except Exception as e:
    print("SQLAlchemy create_engine() FAILED:", repr(e))