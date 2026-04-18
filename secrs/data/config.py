import json
import os
import platform
from pathlib import Path

DB_ENV_VAR = "SECRS_DB"
DATA_ENV_VAR = "SECRS_DATA_DIR"
APP_DIR = "secrs"
CONFIG_FILE = "config.json"
DEFAULT_DB = "secrs.db"


def _get_config_dir() -> Path:
    system = platform.system()
    if system == "Windows":
        base = os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")
    elif system == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")

    return Path(base) / APP_DIR


def _get_data_dir() -> Path:
    system = platform.system()
    if system == "Windows":
        base = os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")
    elif system == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")

    return Path(base) / APP_DIR


def get_db_path() -> Path:
    env_path = os.environ.get(DB_ENV_VAR, "")
    if env_path:
        return Path(env_path)

    config_dir = _get_config_dir()
    config_path = config_dir / CONFIG_FILE

    if config_path.exists():
        try:
            with open(config_path, encoding="utf-8") as file:
                config = json.load(file)
            db_path = config.get("database", "")
            if db_path:
                return Path(db_path)
        except (json.JSONDecodeError, OSError):
            pass

    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir / DEFAULT_DB


def get_data_dir() -> Path:
    env_path = os.environ.get(DATA_ENV_VAR, "")
    if env_path:
        data_dir = Path(env_path)
    else:
        data_dir = _get_data_dir()

    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_filings_dir() -> Path:
    filings_dir = get_data_dir() / "filings"
    filings_dir.mkdir(parents=True, exist_ok=True)
    return filings_dir


def _sanitize_path_part(value: str) -> str:
    return value.replace("/", "-").replace("\\", "-").strip()


def get_filing_path(
    ticker: str,
    filing_type: str,
    accession_number: str,
    *,
    extension: str = ".txt",
) -> Path:
    ticker_dir = _sanitize_path_part(ticker.upper())
    filing_type_dir = _sanitize_path_part(filing_type.upper())
    accession_stem = _sanitize_path_part(accession_number)

    filing_dir = get_filings_dir() / ticker_dir / filing_type_dir
    filing_dir.mkdir(parents=True, exist_ok=True)
    return filing_dir / f"{accession_stem}{extension}"


__all__ = ["get_data_dir", "get_db_path", "get_filings_dir", "get_filing_path"]
