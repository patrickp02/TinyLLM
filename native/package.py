"""Create the self-contained Pi 5 tarball from an export and an ARM64 executable."""
import hashlib
import io
from pathlib import Path
import tarfile


def package():
    source = Path(__file__).resolve().parent
    build = source.parent / "artifacts" / "pi-native"
    name = "tinyllm-native-pi5"
    target = source.parent / (name + ".tar.gz")
    binary = (build / "tinyllm").read_bytes()
    if binary[:6] != b"\x7fELF\x02\x01" or binary[18:20] != b"\xb7\x00":
        raise ValueError("Expected a little-endian Linux ARM64 executable")
    files = [build / f for f in ("tinyllm", "tinyllm.bin", "reference.bin")]
    files += [source / f for f in ("bench.sh", "main.cpp", "engine.h", "workers.h", "tokenizer.h", "README.md")]
    if b"\r" in (source / "bench.sh").read_bytes():
        raise ValueError("bench.sh must use LF line endings")
    hashes = {}
    temporary = target.with_suffix(".tmp")
    with tarfile.open(temporary, "w:gz", compresslevel=1) as tar:
        for path in files:
            info = tar.gettarinfo(str(path), arcname=f"{name}/{path.name}")
            info.mode = 0o755 if path.name in {"tinyllm", "bench.sh"} else 0o644
            with path.open("rb") as f:
                hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
                f.seek(0)
                tar.addfile(info, f)
        checks = "".join(f"{digest}  {file}\n" for file, digest in hashes.items()).encode()
        info = tarfile.TarInfo(f"{name}/SHA256SUMS")
        info.mode = 0o644
        info.size = len(checks)
        tar.addfile(info, io.BytesIO(checks))
    with tarfile.open(temporary, "r:gz") as tar:
        for member in tar:
            with tar.extractfile(member) as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            file = Path(member.name).name
            expected = hashlib.sha256(checks).hexdigest() if file == "SHA256SUMS" else hashes.pop(file)
            if actual != expected:
                raise ValueError(f"Archive checksum failed for {file}")
        if hashes:
            raise ValueError(f"Missing files: {list(hashes)}")
    temporary.replace(target)
    print(f"{target} ({target.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    package()
