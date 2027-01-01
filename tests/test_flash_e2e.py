import io
import os
import tempfile

import pytest
from fixture_fat import fsck_ok

from burner.bootpatch import patch_boot_partition, show_boot_partition_state
from burner.gpt import find_boot_fat
from burner.writer import flash, verify

# A real, decompressed knulli H700 image is the ideal end-to-end fixture.
# Set KNULLI_TEST_IMAGE to a .img (already gunzipped); otherwise the known
# local fixtures are tried in order.
DEFAULT_IMAGES = (
    "/private/var/folders/6w/kkbnj8jd40724hd58nkm609r0000gn/T/opencode/knulli_full.bin",
    "/opt/fdata/burner-test/knulli-devel.img",
)
IMG = os.environ.get("KNULLI_TEST_IMAGE") or next(
    (p for p in DEFAULT_IMAGES if os.path.exists(p)), ""
)


@pytest.mark.skipif(not os.path.exists(IMG) or os.path.getsize(IMG) < 100 * 1024 * 1024,
                    reason="decompressed knulli test image not available")
def test_flash_patch_verify_on_real_image():
    with tempfile.TemporaryDirectory() as tmp:
        target = os.path.join(tmp, "burned.bin")

        with open(IMG, "rb") as src, open(target, "wb") as dst:
            written, records = flash(src, dst)

        with open(target, "rb") as dst:
            failures = verify(dst, records)
            assert not failures, f"verification failed at {failures[:5]}"
            boot = find_boot_fat(dst)
            assert boot["size"] > 100 * 1024 * 1024

        with open(target, "r+b") as dst:
            result = patch_boot_partition(dst, "rg40xx-h")
            assert result["model"] == "rg40xx-h"

        with open(target, "rb") as dst:
            state = show_boot_partition_state(dst)
            assert state["knulli.device"] == "rg40xx-h"
            assert "knulli_device=rg40xx-h" in state["knulli.env"]

        # The patched boot FAT region must still be a valid FAT volume.
        fat_path = os.path.join(tmp, "bootfat.bin")
        with open(IMG, "rb") as src, open(fat_path, "wb") as out:
            src.seek(boot["offset"])
            out.write(src.read(boot["size"]))
        assert fsck_ok(fat_path), f"boot FAT failed the platform fsck: {fat_path}"


def test_verify_detects_and_repairs_corruption():
    """Simulates an SD reader glitch: corrupt one byte in the written target,
    verify must flag the exact chunk, and repair must rewrite it and pass."""
    import os

    from burner.writer import flash, repair, verify

    with tempfile.TemporaryDirectory() as tmp:
        img = os.path.join(tmp, "test.img")
        card = os.path.join(tmp, "card.bin")
        data = os.urandom(33_554_432)  # 32 MiB -> four 8 MiB chunks
        with open(img, "wb") as fh:
            fh.write(data)
        with open(img, "rb") as src, open(card, "wb") as dst:
            written, records = flash(src, dst)
        assert written == len(data) and len(records) == 4

        pos = 16 * 1024 * 1024 + 12345
        with open(card, "r+b") as dst:
            dst.seek(pos)
            current = dst.read(1)[0]
            dst.seek(pos)
            dst.write(bytes([(current + 1) % 256]))

        with open(card, "rb") as dst:
            failures = verify(dst, records, retries=0)
        assert len(failures) == 1 and failures[0][0] == 16 * 1024 * 1024

        with open(img, "rb") as src, open(card, "r+b") as dst:
            remaining = repair(src, dst, records, failures)
        assert not remaining
        with open(card, "rb") as dst:
            dst.seek(pos)
            assert dst.read(1) == data[pos:pos + 1]


def test_flash_recovers_when_windows_refuses_a_chunk():
    """Windows refuses raw writes that overlap a mounted volume.

    The fixture is a drive with one mounted volume starting at 37,748,736 (the
    offset of the knulli boot partition on a real card): the 8 MiB chunk that
    straddles that boundary is refused. The recovery hook is what re-locks the
    volume, and the flash has to reach the end anyway.
    """
    from burner.writer import flash

    class Drive:
        def __init__(self, volume_start):
            self.buf = bytearray()
            self.pos = 0
            self.volume_start = volume_start
            self.mounted = True
            self.denials = 0
            self.recoveries = 0

        def seek(self, off):
            self.pos = off
            return off

        def write(self, data):
            if self.mounted and self.pos < self.volume_start < self.pos + len(data):
                self.denials += 1
                raise OSError(9, "Bad file descriptor")  # what CPython reports
            need = self.pos + len(data)
            if len(self.buf) < need:
                self.buf.extend(b"\x00" * (need - len(self.buf)))
            self.buf[self.pos:need] = data
            self.pos = need
            return len(data)

        def flush(self):
            pass

    drive = Drive(37_748_736)
    data = os.urandom(48 * 1024 * 1024)

    def recover(exc, offset):
        drive.recoveries += 1
        drive.mounted = False
        return True

    written, records = flash(io.BytesIO(data), drive, recovery=recover)
    assert drive.denials == 1 and drive.recoveries == 1
    assert written == len(data)
    assert bytes(drive.buf) == data
    assert len(records) == 6


def test_flash_gives_up_when_recovery_is_not_possible():
    from burner.writer import flash

    class AlwaysDenied:
        def seek(self, off):
            return off

        def write(self, data):
            raise OSError(9, "Bad file descriptor")

        def flush(self):
            pass

    with pytest.raises(OSError) as exc:
        flash(io.BytesIO(b"x" * 1024), AlwaysDenied(), chunk=512,
             recovery=lambda e, o: False)
    assert "write at offset 0" in str(exc.value)


class _SparseCard:
    """A card that reports `size` bytes but keeps data only below `real`.

    Past `real` it drops writes and reads zeros ("drop"), or maps the offset
    back onto real storage ("wrap"), the two ways fake-capacity cards behave.
    """

    def __init__(self, size, real=None, mode="drop"):
        self.size, self.real, self.mode = size, real or size, mode
        self.store, self.pos = {}, 0

    def _phys(self, off):
        if off < self.real:
            return off
        return off % self.real if self.mode == "wrap" else None

    def seek(self, off):
        self.pos = off

    def write(self, data):
        phys = self._phys(self.pos)
        if phys is not None:
            self.store[phys] = bytes(data)
        return len(data)

    def read(self, n):
        phys = self._phys(self.pos)
        return self.store.get(phys, bytes(n)) if phys is not None else bytes(n)

    def flush(self):
        pass


def test_probe_real_capacity_flags_cards_that_lose_data_past_their_real_size():
    from burner.writer import probe_real_capacity

    gib = 1 << 30
    assert probe_real_capacity(_SparseCard(64 * gib), 64 * gib) is None
    # Drops writes past 32 GiB: the probe point at 32 GiB is the first to lose data.
    assert probe_real_capacity(_SparseCard(64 * gib, 32 * gib), 64 * gib) == 32 * gib
    # Wraps past 32 GiB: 36 GiB lands on 4 GiB, so the two points share data.
    lost = probe_real_capacity(_SparseCard(64 * gib, 32 * gib, "wrap"), 64 * gib)
    assert lost is not None and 32 * gib <= lost <= 36 * gib
