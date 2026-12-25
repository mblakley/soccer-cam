# ruff: noqa
"""Run as the service's account: what may it do in each place?"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, r"C:\try\repo")
from video_grouper.utils import service_access as sa

out = {"whoami": os.popen("whoami /all /fo csv").read()}


def attempt(f):
    try:
        return f() or "yes"
    except Exception as e:
        return f"NO {type(e).__name__}: {e}"


def use(folder):
    r = {"make": attempt(lambda: folder.mkdir(exist_ok=True) or "yes")}

    def give():
        import win32security as w

        # As the folder's owner. Not through CreateFile, which also asks for SYNCHRONIZE.
        kind = w.DACL_SECURITY_INFORMATION
        d = w.GetFileSecurity(str(folder), kind)
        if sa._list_allows(d.GetSecurityDescriptorDacl(), True):
            return "already"
        text = w.ConvertSecurityDescriptorToStringSecurityDescriptor(d, 1, kind)
        at = text.index("(")
        entry = f"(A;OICI;{sa.MODIFY:#x};;;{sa.ACCOUNT_SID})"
        new = w.ConvertStringSecurityDescriptorToSecurityDescriptor(
            text[:at] + entry + text[at:], 1
        )
        w.SetFileSecurity(str(folder), kind, new)
        return "added itself"

    r["own access"] = (
        attempt(give) if sa.keeps_access_lists(folder) else "no access lists"
    )

    def work():
        sub = folder / "2026.12.24-10.00.00"
        sub.mkdir()
        a = sub / "a.mp4"
        a.write_bytes(b"x" * 1000)
        a.rename(sub / "b.mp4")
        assert (sub / "b.mp4").read_bytes() == b"x" * 1000
        (sub / "b.mp4").unlink()
        sub.rmdir()
        (folder / "kept.txt").write_text("by the service")

    r["work in it"] = attempt(work)
    return r


job = json.loads(Path(r"C:\try\job.json").read_text(encoding="utf-8-sig"))
for name, path in job["use"].items():
    out[name] = use(Path(path))
v = Path(job["videos"])
out["list Videos"] = attempt(lambda: str(sorted(os.listdir(v))))
out["read a private video"] = attempt(
    lambda: (v / "private.mp4").read_bytes() and "yes"
)
out["change a private video"] = attempt(
    lambda: (v / "private.mp4").write_text("x") and "yes"
)
out["delete a private video"] = attempt((v / "private.mp4").unlink)
out["file loose in Videos"] = attempt(
    lambda: (v / "loose.txt").write_text("x") and "yes"
)
out["list a private folder"] = attempt(lambda: str(os.listdir(v / "Family")))
out["list the user's folder"] = attempt(lambda: str(os.listdir(v.parent)))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
