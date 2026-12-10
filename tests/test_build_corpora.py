# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import io
import tarfile
from pathlib import Path

from compression_bench.build_corpora import _BUILDERS, DOWNLOADS
from compression_bench.corpora import CORPORA


def _kernel_tarball(path: Path, members: list[tuple[str, bytes]], mtime: int) -> None:
    with tarfile.open(path, "w:xz") as t:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.uid, info.uname, info.mode = len(data), mtime, 1000, "torvalds", 0o664
            t.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("linux-6.13.2/include/link.h")
        link.type, link.linkname = tarfile.SYMTYPE, "a.h"
        t.addfile(link)


def test_linux_headers_is_a_deterministic_tar_of_the_include_trees(tmp_path: Path) -> None:
    members = [
        ("linux-6.13.2/kernel/fork.c", b"int fork;\n"),
        ("linux-6.13.2/drivers/gpu/drm/amd/include/asic_reg/gc.h", b"#define REG 0x1\n"),
        ("linux-6.13.2/arch/arm/mach-omap1/include/mach/irqs.h", b"#define IRQ 2\n"),
        ("linux-6.13.2/include/linux/sched.h", b"struct task;\n"),
        ("linux-6.13.2/arch/x86/include/asm/io.h", b"#define IO 1\n"),
        ("linux-6.13.2/Makefile", b"all:\n"),
    ]
    builds = []
    for i, (order, mtime) in enumerate([(members, 1_700_000_000), (members[::-1], 1_800_000_000)]):
        (tmp_path / str(i)).mkdir()
        _kernel_tarball(tmp_path / str(i) / "linux-6.13.2.tar.xz", order, mtime)
        builds.append(b"".join(_BUILDERS["linux_headers"](str(tmp_path / str(i)))))
    # Member order and metadata in the release do not change a byte; only regular .h files of include/ and
    # arch/<arch>/include/ go in, sorted.
    assert builds[0] == builds[1]
    with tarfile.open(fileobj=io.BytesIO(builds[0])) as t:
        assert [(m.name, m.mtime, m.uid, m.uname, m.mode, t.extractfile(m).read()) for m in t] == [
            ("linux-6.13.2/arch/x86/include/asm/io.h", 0, 0, "", 0o644, b"#define IO 1\n"),
            ("linux-6.13.2/include/linux/sched.h", 0, 0, "", 0o644, b"struct task;\n"),
        ]
    # Every corpus but eroica (looked up in the archive.org item at download time) has pinned downloads.
    assert set(DOWNLOADS) | {"eroica"} == set(CORPORA)
