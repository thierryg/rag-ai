"""End-to-end test of install.sh in disposable distribution containers.

Opt-in (slow, needs docker and network access to PyPI for third-party dependencies):

    LOCAL_RAG_DOCKER_TESTS=1 python3 -m unittest tests.integration.test_deploy_install -v
    LOCAL_RAG_DOCKER_IMAGES="debian:12 rockylinux:9" ...   # subset

The repository is streamed into the container with tar (it works even when the
repository lives on a filesystem the docker daemon cannot bind-mount). The local
package is installed from that copy, never from PyPI. Containers run with --rm.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tarfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGES = "debian:12 ubuntu:24.04 rockylinux:9 fedora:43 opensuse/leap:15.6 archlinux:latest"

# Minimal tools the scenario needs (never Python: install.sh must install it in --system mode).
PREP = {
    "debian": "apt-get -qq update >/dev/null",
    "ubuntu": "apt-get -qq update >/dev/null",
    "rockylinux": "dnf -q -y install shadow-utils util-linux >/dev/null",
    "fedora": "dnf -q -y install shadow-utils util-linux >/dev/null",
    "opensuse": "zypper -q -n install tar shadow util-linux gzip >/dev/null",
    "archlinux": "true",
}


def repo_tar() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for rel in ("install.sh", "pyproject.toml", "README.md", "src", "deploy",
                    "tests/integration/deploy_install_scenario.sh"):
            tar.add(ROOT / rel, arcname=rel,
                    filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti)
        for md in sorted((ROOT / "docs" / "chapters").glob("0[1-3]-*.md")):
            tar.add(md, arcname=f"docs-sample/{md.name}")
    return buf.getvalue()


@unittest.skipUnless(os.environ.get("LOCAL_RAG_DOCKER_TESTS") == "1" and shutil.which("docker"),
                     "set LOCAL_RAG_DOCKER_TESTS=1 (needs docker)")
class InstallInContainers(unittest.TestCase):
    maxDiff = None

    def test_install_scenario(self):
        payload = repo_tar()
        for image in os.environ.get("LOCAL_RAG_DOCKER_IMAGES", DEFAULT_IMAGES).split():
            family = image.split("/")[0].split(":")[0]
            with self.subTest(image=image):
                script = (f"set -e; {PREP[family]}; mkdir /src; tar -x -C /src; "
                          "bash /src/tests/integration/deploy_install_scenario.sh")
                r = subprocess.run(["docker", "run", "--rm", "-i", image, "bash", "-c", script],
                                   input=payload, capture_output=True, timeout=3600, check=False)
                out = r.stdout.decode(errors="replace") + r.stderr.decode(errors="replace")
                print(f"\n===== {image} (exit {r.returncode})\n{out[-4000:]}")
                self.assertEqual(r.returncode, 0, out[-4000:])
                self.assertIn("SCENARIO OK", out)


if __name__ == "__main__":
    unittest.main()
