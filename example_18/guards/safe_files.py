"""
safe_files.py: open a file the MODEL named, without letting it reach anything else.

The model chooses the file name, and the model can be manipulated. So a name like
"../../.env" or "/etc/passwd" must fail, however it is written.

Checks, in order:
    1. the name is a plain file name: no "/", no "\\", no "..", no NUL byte, not hidden (".env")
    2. allowed suffix only (.txt, .md)
    3. resolve() follows symlinks; the REAL path must still be inside the folder
       (is_relative_to, not startswith: "/srv/attachments_old" starts with "/srv/attachments")
    4. open with O_NOFOLLOW: if the last part became a symlink AFTER step 3 (a race,
       "time of check to time of use"), opening fails instead of following it
    5. fstat on the OPEN file: must be a regular file (not a FIFO or a device) and small enough
    6. on Linux, /proc/self/fd/N says where the open file REALLY is: checked once more
    7. read at most max_bytes + 1, decode UTF-8 strictly

Every failure raises UnsafePath(reason). The reason is a short code; the path the model
asked for is NOT put into the message (it may be an attack string we do not want to echo).
"""
import os
import re
import stat
from pathlib import Path

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,99}$")


class UnsafePath(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class SafeFolder:
    def __init__(self, root: str | Path, max_bytes: int = 20_000,
                 suffixes: frozenset[str] = frozenset({".txt", ".md"})):
        self.root = Path(root).resolve(strict=True)
        self.max_bytes = max_bytes
        self.suffixes = suffixes

    def path_for(self, name: str) -> Path:
        if not isinstance(name, str) or "\x00" in name:
            raise UnsafePath("bad_name")
        if "/" in name or "\\" in name or ".." in name:
            raise UnsafePath("path_separator")
        if not SAFE_NAME.match(name):
            raise UnsafePath("bad_name")
        if Path(name).suffix.lower() not in self.suffixes:
            raise UnsafePath("suffix_not_allowed")
        real = (self.root / name).resolve()
        if not real.is_relative_to(self.root):
            raise UnsafePath("outside_folder")          # a symlink pointing out of the folder
        return real

    def list_names(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir()
                      if p.is_file() and not p.is_symlink() and p.suffix.lower() in self.suffixes)

    def read_text(self, name: str) -> str:
        path = self.path_for(name)
        # O_NONBLOCK: opening a FIFO would otherwise wait forever for a writer.
        flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
                 | getattr(os, "O_NONBLOCK", 0))
        try:
            fd = os.open(path, flags)
        except FileNotFoundError:
            raise UnsafePath("not_found") from None
        except OSError:                                 # ELOOP: it is a symlink now
            raise UnsafePath("cannot_open") from None
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise UnsafePath("not_a_regular_file")
            if info.st_size > self.max_bytes:
                raise UnsafePath("too_large")
            proc_link = f"/proc/self/fd/{fd}"
            if os.path.exists(proc_link):
                where = Path(os.readlink(proc_link))
                if not where.is_relative_to(self.root):
                    raise UnsafePath("outside_folder")
            data = os.read(fd, self.max_bytes + 1)
        finally:
            os.close(fd)
        if len(data) > self.max_bytes:                  # the file grew after fstat
            raise UnsafePath("too_large")
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            raise UnsafePath("not_utf8") from None
