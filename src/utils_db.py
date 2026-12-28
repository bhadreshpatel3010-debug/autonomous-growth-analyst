from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TEMP_DIR = DATA_DIR / "duckdb_temp"
DB_PATH = DATA_DIR / "warehouse.duckdb"

def get_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Connects to DuckDB on D: with strict low-RAM streaming limits."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(DB_PATH), read_only=read_only)
    if not read_only:
        con.execute("SET memory_limit = '1.5GB';")
        con.execute("SET threads = 2;")
        con.execute(f"SET temp_directory = '{TEMP_DIR.as_posix()}';")
        con.execute("SET preserve_insertion_order = false;")
    return con
