"""Persistent per-workspace AprilTag reference registry."""
import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path

class Registry:
    def __init__(self,path):
        self.path=Path(path)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS markers(
                tag_id INTEGER PRIMARY KEY CHECK(tag_id BETWEEN 0 AND 586),
                measured_size_m REAL NOT NULL CHECK(measured_size_m BETWEEN .02 AND .25),
                floor TEXT NOT NULL, room TEXT NOT NULL,
                x_m REAL,y_m REAL,z_m REAL,yaw_deg REAL,note TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=10)
        db.row_factory=sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self,tag_id,measured_size_m,floor="",room="",x_m=None,y_m=None,z_m=None,yaw_deg=None,note=""):
        if type(tag_id) is not int or not 0<=tag_id<=586:
            raise ValueError("Invalid tag36h11 ID")
        if not math.isfinite(measured_size_m) or not .02<=measured_size_m<=.25:
            raise ValueError("Measured black border must be 20-250 mm")
        if any(v is not None and not math.isfinite(v) for v in (x_m,y_m,z_m,yaw_deg)):
            raise ValueError("Non-finite coordinates")
        with self.connect() as db:
            db.execute("""INSERT INTO markers(tag_id,measured_size_m,floor,room,x_m,y_m,z_m,yaw_deg,note)
                          VALUES(?,?,?,?,?,?,?,?,?)
                          ON CONFLICT(tag_id) DO UPDATE SET
                          measured_size_m=excluded.measured_size_m,floor=excluded.floor,room=excluded.room,
                          x_m=excluded.x_m,y_m=excluded.y_m,z_m=excluded.z_m,yaw_deg=excluded.yaw_deg,
                          note=excluded.note,updated_at=CURRENT_TIMESTAMP""",
                       (tag_id,measured_size_m,floor,room,x_m,y_m,z_m,yaw_deg,note))

    def list(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM markers ORDER BY tag_id")]

    def as_capture_registry(self):
        return {"family":"tag36h11","units":"m","markers":self.list()}
