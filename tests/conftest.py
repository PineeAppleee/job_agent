import pytest
import db


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("RETRY_BASE_DELAY", "0")
    monkeypatch.chdir(tmp_path)  # so ./outbox is created in a temp dir
    db.init()
