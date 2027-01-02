"""Native library reuse, invalidation and recovery without a GPU."""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from jimgw.core.single_event import native_cache

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Native shared libraries")


@pytest.fixture
def build(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    monkeypatch.setenv("JIM_NATIVE_CACHE_DIR", str(root))
    for name in ("source.cc", "ffi.h", "waveform.h"):
        (tmp_path / name).write_text(name)
    source = tmp_path / "source.cc"
    version = {"nvcc": "12.8", "g++": "13.2", "c++": "13.2", "cpu": "one"}
    compiles = []

    def probe(*args):
        if "--version" in args:
            return version[Path(args[0]).name].encode()
        if "-dM" in args:
            return version["cpu"].encode()
        assert "-M" in args and "-o" not in args and args[-1] == str(source)
        header = next(a[2:] for a in args if a.startswith("-I"))
        return f"source.o: {source} {tmp_path}/ffi.h \\\n {tmp_path}/waveform.h {header}/coefficients.inc".encode()

    def compile_library(command, *, check):
        assert check and "-shared" in command
        compiles.append(command)
        Path(command[-1]).write_bytes(f"object {len(compiles)}".encode())

    monkeypatch.setattr(native_cache, "_probe", probe)
    monkeypatch.setattr(native_cache.shutil, "which", lambda name: str(tmp_path / name))
    monkeypatch.setattr(native_cache.subprocess, "run", compile_library)
    monkeypatch.delenv("NVCC_CCBIN", raising=False)
    for name in ("nvcc", "c++", "g++"):
        (tmp_path / name).touch()

    def invoke(arch="80", contents="coefficients"):
        folder = tmp_path / f"build-{len(list(tmp_path.glob('build-*')))}"
        folder.mkdir()
        (folder / "coefficients.inc").write_text("fixed")
        (folder / "tables.inc").write_text(contents)
        flags = (
            ["nvcc", "-x", "cu", f"-arch=sm_{arch}"]
            if arch
            else ["c++", "-march=native"]
        )
        cache = native_cache.NativeCache()
        output = folder / "result.so"
        cache.build([*flags, "-shared", f"-I{folder}"], source, folder, output)
        return cache.status, output.read_bytes()

    return invoke, root, version, compiles


def test_cache_inputs(build, tmp_path, monkeypatch):
    invoke, _, version, compiles = build
    assert invoke() == ("miss", b"object 1")
    assert invoke() == ("hit", b"object 1")
    assert invoke(arch="90")[0] == "miss"
    assert invoke(contents="changed")[0] == "miss"
    assert invoke() == ("hit", b"object 1")
    for filename in ("ffi.h", "waveform.h", "source.cc"):
        (tmp_path / filename).write_text("different")
        assert invoke()[0] == "miss"
    for compiler in ("nvcc", "g++"):
        version[compiler] = "updated"
        assert invoke()[0] == "miss"
    monkeypatch.setenv("NVCC_PREPEND_FLAGS", "-lineinfo")
    assert invoke()[0] == "miss"
    assert invoke(arch=None)[0] == "miss"
    assert invoke(arch=None)[0] == "hit"
    version["cpu"] = "two"
    assert invoke(arch=None)[0] == "miss"
    assert len(compiles) == 11


def test_cache_damage(build, tmp_path):
    invoke, root, _, _ = build
    invoke()
    (entry,) = root.iterdir()
    assert root.stat().st_mode & 0o077 == 0
    original = entry.read_bytes()
    entry.write_bytes(original[:-1] + b"!")
    assert invoke() == ("miss", b"object 2")
    assert invoke() == ("hit", b"object 2")
    invoke(arch="90")
    other = next(path for path in root.iterdir() if path != entry)
    entry.write_bytes(other.read_bytes())
    assert invoke() == ("miss", b"object 4")
    entry.unlink()
    entry.symlink_to(other)
    assert invoke() == ("unavailable", b"object 5")
    assert entry.is_symlink()
    assert invoke(arch="90") == ("hit", b"object 3")


def test_cache_bypass(build, monkeypatch):
    invoke, root, _, _ = build
    root.write_text("unavailable")
    assert invoke()[0] == "unavailable"
    root.unlink()
    root.mkdir(mode=0o700)
    root.chmod(0o755)
    assert invoke()[0] == "unavailable"
    root.chmod(0o700)
    monkeypatch.setenv("JIM_NATIVE_CACHE_DIR", "off")
    assert invoke()[0] == "disabled"
    assert not list(root.iterdir())


def test_failed_build_is_not_published(build, monkeypatch):
    invoke, root, _, _ = build

    def fail(command, **kwargs):
        Path(command[-1]).write_bytes(b"partial")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(native_cache.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        invoke()
    assert not list(root.iterdir())


def test_concurrent_publication(tmp_path):
    entry = tmp_path / "test.bin"
    objects = [b"a" * 32768, b"b" * 16384]
    ready = Barrier(2, timeout=5)

    def publish(data):
        ready.wait()
        native_cache._publish(entry, data)
        assert native_cache._read(entry) in objects

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(publish, objects))
    assert list(tmp_path.iterdir()) == [entry]


def test_fresh_processes(tmp_path, monkeypatch):
    """Build and load real native code from separate Python interpreters."""
    if not shutil.which("c++"):
        pytest.skip("C++ compiler unavailable")
    monkeypatch.setenv("JIM_NATIVE_CACHE_DIR", str(tmp_path / "cache"))
    code = """
import ctypes, sys
from pathlib import Path
from jimgw.core.single_event import fused, native_cache
folder = Path(sys.argv[1])
folder.mkdir()
cache = native_cache.NativeCache()
lib = fused.compile_native(folder, "cpu", cache=cache)
assert ctypes.CDLL(str(lib))
print(cache.status)
"""
    for expected in ("miss", "hit"):
        result = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path / expected)],
            text=True,
            capture_output=True,
            check=True,
        )
        assert result.stdout.strip().splitlines()[-1] == expected, result.stderr


def test_changed_during_build(build, tmp_path, monkeypatch):
    invoke, root, _, _ = build
    compile_library = native_cache.subprocess.run

    def change(command, **kwargs):
        compile_library(command, **kwargs)
        (tmp_path / "waveform.h").write_text("new header")

    monkeypatch.setattr(native_cache.subprocess, "run", change)
    assert invoke() == ("unavailable", b"object 1")
    assert not list(root.iterdir())


def test_cache_failures_are_optional(build, monkeypatch):
    invoke, root, _, _ = build

    def timeout(*args):
        raise subprocess.TimeoutExpired(args, timeout=30)

    def full(*args):
        raise OSError("no space")

    with monkeypatch.context() as m:
        m.setattr(native_cache, "_probe", timeout)
        assert invoke() == ("unavailable", b"object 1")
    monkeypatch.setattr(native_cache, "_publish", full)
    assert invoke() == ("unavailable", b"object 2")
    assert not list(root.iterdir())
