#!/usr/bin/env bash
# tools/build-rootfs.sh — build the published Firecracker
# rootfs image. Run on a Linux host with sudo. Output:
#   target/bicera-rootfs-<ver>.ext4
# plus a manifest.json with the SHA-256 of the
# BICERA-built rootfs and the Firecracker-recommended
# kernel (`vmlinux-5.10.220`).
#
# The runtime (`crates/bicera-runtime/src/firecracker.rs`)
# expects these files at:
#   $XDG_CACHE_HOME/bicera/firecracker-assets/vmlinux-5.10.220
#   $XDG_CACHE_HOME/bicera/firecracker-assets/bicera-rootfs-3.19-x86_64.ext4
#   $XDG_CACHE_HOME/bicera/firecracker-assets/manifest.json
# (or wherever `BICERA_FIRECRACKER_ASSETS` points.)
#
# To run end-to-end:
#   VER=3.19.1 ./tools/build-rootfs.sh
#   sudo install -m 0755 target/bicera-rootfs-3.19-x86_64.ext4 \
#     ~/.cache/bicera/firecracker-assets/
#   # The kernel is from the Firecracker docs. The URL
#   # below is the canonical "no-network" path; for
#   # the real release use the URL listed in
#   # https://github.com/firecracker-microvm/firecracker/blob/main/docs/rootfs-and-kernel-setup.md

set -euo pipefail

VER="${VER:-3.19.1}"
ARCH="${ARCH:-x86_64}"
ASSETS_DIR="${ASSETS_DIR:-$HOME/.cache/bicera/firecracker-assets}"
OUT_DIR="${OUT_DIR:-target}"
WORK="$(mktemp -d)"
trap "rm -rf '$WORK'" EXIT

mkdir -p "$OUT_DIR" "$ASSETS_DIR"

# ---------------------------------------------------------------------
# 1. Alpine 3.19 minirootfs.
# ---------------------------------------------------------------------
ALPINE="alpine-minirootfs-${VER}-${ARCH}.tar.gz"
ALPINE_URL="https://dl-cdn.alpinelinux.org/alpine/v3.19/releases/${ARCH}/${ALPINE}"
echo "==> downloading Alpine ${VER} minirootfs"
curl -fSL -o "$WORK/$ALPINE" "$ALPINE_URL"
mkdir -p "$WORK/root"
tar -xzf "$WORK/$ALPINE" -C "$WORK/root"

# ---------------------------------------------------------------------
# 2. Custom /sbin/init — the symlink target. The
#    guest's BusyBox `init` invokes /sbin/init; we
#    replace the *target* of the symlink (so the
#    /etc/inittab / rcS structure is bypassed
#    entirely) with a single shell script.
# ---------------------------------------------------------------------
echo "==> writing /sbin/init"
cat > "$WORK/root/sbin/init" <<'INIT'
#!/bin/sh
# BICERA guest init. The host mounts a 9p share
# at /etc/bicera containing cmd.sh, stdout, stderr,
# exit_code. We execute cmd.sh, capture output,
# then power off.
set -e
mount -t proc none /proc
mount -t sysfs none /sys
mount -t devtmpfs none /dev
mkdir -p /etc/bicera
mount -t 9p -o trans=virtio share /etc/bicera
sh /etc/bicera/cmd.sh > /etc/bicera/stdout 2> /etc/bicera/stderr
echo $? > /etc/bicera/exit_code
sync
umount /etc/bicera
poweroff -f
INIT
chmod 0755 "$WORK/root/sbin/init"

# ---------------------------------------------------------------------
# 3. Pack into a sparse ext4 image.
# ---------------------------------------------------------------------
ROOTFS_NAME="bicera-rootfs-3.19-${ARCH}.ext4"
echo "==> packing into $ROOTFS_NAME"
truncate -s 64M "$WORK/rootfs.ext4"
mkfs.ext4 -F -L bicera "$WORK/rootfs.ext4"
MNT="$(mktemp -d)"
sudo mount "$WORK/rootfs.ext4" "$MNT"
sudo cp -a "$WORK/root/." "$MNT/"
sudo umount "$MNT"
rmdir "$MNT"
mv "$WORK/rootfs.ext4" "$OUT_DIR/$ROOTFS_NAME"

# ---------------------------------------------------------------------
# 4. Kernel — the Firecracker-recommended vmlinux-5.10.
#    The official release URL is at
#    https://github.com/firecracker-microvm/firecracker/releases
#    (asset: `vmlinux-5.10`). The build script downloads
#    the v1.10.1 release as a stable pin. Update the
#    version if you want a newer kernel.
# ---------------------------------------------------------------------
FC_VER="${FC_VER:-1.10.1}"
KERNEL_NAME="vmlinux-5.10.220"
KERNEL_URL="https://github.com/firecracker-microvm/firecracker/releases/download/v${FC_VER}/${KERNEL_NAME}"
echo "==> downloading Firecracker-recommended kernel"
curl -fSL -o "$OUT_DIR/$KERNEL_NAME" "$KERNEL_URL"
chmod 0644 "$OUT_DIR/$KERNEL_NAME"

# ---------------------------------------------------------------------
# 5. Manifest with SHA-256s.
# ---------------------------------------------------------------------
echo "==> writing manifest.json"
KERNEL_SHA="$(sha256sum "$OUT_DIR/$KERNEL_NAME" | awk '{print $1}')"
ROOTFS_SHA="$(sha256sum "$OUT_DIR/$ROOTFS_NAME" | awk '{print $1}')"
cat > "$OUT_DIR/manifest.json" <<EOF
{
  "$KERNEL_NAME": "$KERNEL_SHA",
  "$ROOTFS_NAME": "$ROOTFS_SHA"
}
EOF

# ---------------------------------------------------------------------
# 6. Install into the runtime's assets cache.
# ---------------------------------------------------------------------
echo "==> installing to $ASSETS_DIR"
cp -n "$OUT_DIR/$KERNEL_NAME" "$ASSETS_DIR/" || true
cp -n "$OUT_DIR/$ROOTFS_NAME" "$ASSETS_DIR/" || true
cp -n "$OUT_DIR/manifest.json" "$ASSETS_DIR/" || true

echo
echo "Done."
echo "  kernel      : $ASSETS_DIR/$KERNEL_NAME"
echo "  rootfs      : $ASSETS_DIR/$ROOTFS_NAME"
echo "  manifest    : $ASSETS_DIR/manifest.json"
echo
echo "Verify the runtime sees the assets:"
echo "  cargo run -p bicera-cli -- runtime check"
