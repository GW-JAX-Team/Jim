"""Reuse native libraries across processes with the same build inputs."""

import hashlib
import logging
import os
import platform
import shlex
import shutil
import stat
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import jax

logger = logging.getLogger(__name__)

_CACHE_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    subprocess.SubprocessError,
    PackageNotFoundError,
)


def _root():
    location = os.environ.get("JIM_NATIVE_CACHE_DIR")
    if location:
        root = Path(location).expanduser()
    else:
        base = os.environ.get("XDG_CACHE_HOME")
        root = (Path(base) if base else Path.home() / ".cache") / "jimgw" / "native"
    if not root.is_absolute():
        raise ValueError("Expected an absolute native cache path")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("Native cache must be a private directory owned by this user")
    return root


def _probe(*args):
    return subprocess.run(
        list(args), input=b"", check=True, capture_output=True, timeout=30
    ).stdout


def _compiler(name):
    exe = shutil.which(name)
    if not exe:
        raise FileNotFoundError(name)
    path = Path(exe).resolve()
    info = path.stat()
    return (path, info.st_size, info.st_mtime_ns, _probe(exe, "--version"))


def _key(flags, source, include):
    compiler = flags[0]
    identity = [
        "jim-native-v1",
        platform.system(),
        platform.machine(),
        platform.release(),
        jax.__version__,
        version("jaxlib"),
        _compiler(compiler),
        [arg if arg != f"-I{include}" else "-I<generated>" for arg in flags],
    ]
    if compiler == "nvcc":
        host = os.environ.get("NVCC_CCBIN", "g++")
        if Path(host).is_dir():
            host = str(Path(host) / "g++")
        identity.extend(
            [
                _compiler(host),
                os.getenv("NVCC_PREPEND_FLAGS"),
                os.getenv("NVCC_APPEND_FLAGS"),
            ]
        )
    elif "-march=native" in flags:
        identity.append(
            _probe(compiler, "-march=native", "-dM", "-E", "-x", "c++", "-")
        )

    # Ask the compiler for all transitive headers, including the toolkit and JAX FFI.
    dependencies = _probe(
        *(arg for arg in flags if arg != "-shared"), "-M", str(source)
    )
    _, separator, names = os.fsdecode(dependencies).replace("\\\n", " ").partition(":")
    if not separator:
        raise ValueError("Missing compiler dependencies")
    files = {Path(p) for p in shlex.split(names)}
    if source not in files or not any(p.name == "ffi.h" for p in files):
        raise ValueError("Incomplete compiler dependencies")
    # Include generated tables even when preprocessing selects just one target.
    files.update(include.glob("*.inc"))
    key = hashlib.sha256(repr(identity).encode())
    for path in sorted(files, key=lambda p: _label(p, include)):
        key.update(os.fsencode(_label(path, include)) + b"\0")
        with path.open("rb") as stream:
            key.update(hashlib.file_digest(stream, "sha256").digest())
    return key.hexdigest()


def _label(path, include):
    return f"<generated>/{path.name}" if path.parent == include else str(path)


def _read(entry):
    try:
        fd = os.open(entry, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise ValueError("Unsafe native cache entry")
        digest = stream.read(32)
        data = stream.read()
    if data and digest == hashlib.sha256(entry.name.encode() + data).digest():
        return data
    return None


def _publish(entry, data):
    with TemporaryDirectory(dir=entry.parent) as tmp:
        path = Path(tmp) / "library"
        path.write_bytes(hashlib.sha256(entry.name.encode() + data).digest() + data)
        path.chmod(0o600)
        os.replace(path, entry)


class NativeCache:
    """Track whether one native build was reused, compiled or bypassed."""

    def __init__(self):
        self.status = "disabled"

    def build(self, flags, source, include, output):
        """Copy a verified library into the build directory or compile it there."""
        command = [*flags, str(source), "-o", str(output)]
        entry = None
        self.status = "disabled"
        if os.name == "posix" and os.getenv("JIM_NATIVE_CACHE_DIR") != "off":
            try:
                root = _root()
                key = _key(flags, source, include)
                path = root / (key + ".bin")
                data = _read(path)
                if data is not None:
                    output.write_bytes(data)
                    self.status = "hit"
                    return
                entry = path
            except _CACHE_ERRORS as exc:
                logger.warning("Native cache unavailable (%s). Building locally.", exc)
                self.status = "unavailable"
        subprocess.run(command, check=True)
        if entry is not None:
            try:
                if _key(flags, source, include) != entry.stem:
                    raise ValueError("Native build inputs changed during compilation")
                _publish(entry, output.read_bytes())
                self.status = "miss"
            except _CACHE_ERRORS as exc:
                logger.warning("Unable to save native library (%s).", exc)
                self.status = "unavailable"
