from hashlib import sha256
import subprocess

import pytest

from tests import repository_inventory as inventory


def test_inventory_tracks_committed_bytes_renames_and_direct_references(tmp_path, monkeypatch):
    repo = tmp_path / "独立 路径"
    repo.mkdir()
    monkeypatch.setattr(inventory, "ROOT", repo)
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                        "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false",
                        "-c", "core.hooksPath=" + str(repo / "unused"), *args], cwd=repo, check=True)

    def put(name, body):
        path = repo / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(body.encode())

    git("init", "--quiet")
    put("old.py", "pass")
    put("src/app/one.py", "original = True")
    git("add", ".")
    git("commit", "-qm", "base")
    (repo / "old.py").rename(repo / "src/app/two.py")
    put("tests/test_one.py", "from app import one\nasync def test_check(): pass")
    put("src/app/nested/check.py", "from .. import two")
    put("ui/计量.ts", "export default 0")
    put("ui/tests/check.test.ts", "import x from '../计量'")
    git("add", "-A")
    git("commit", "-qm", "measure")
    put("src/app/one.py", "uncommitted text")
    rows = {r["path"]: r for r in inventory.inventory("HEAD", "HEAD^")}
    assert rows["old.py"]["decision"] == "移除"
    assert rows["src/app/one.py"]["decision"] == "保留"
    assert rows["src/app/one.py"]["sha256"] == sha256(b"original = True").hexdigest()
    assert rows["src/app/one.py"]["directTests"] == ["tests/test_one.py"]
    assert rows["src/app/nested/check.py"]["directReferences"] == ["src/app/two.py"]
    assert rows["src/app/two.py"]["decision"] == "已调整"
    assert rows["tests/test_one.py"]["testDefinitions"] == 1
    assert rows["ui/计量.ts"]["directTests"] == ["ui/tests/check.test.ts"]
    git("update-index", "--add", "--cacheinfo", "120000",
        inventory._git("rev-parse", "HEAD:src/app/one.py").decode().strip(), "link")
    git("commit", "-qm", "symlink")
    with pytest.raises(ValueError, match="link"):
        list(inventory.inventory("HEAD", "HEAD^"))
