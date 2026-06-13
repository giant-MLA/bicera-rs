#!/usr/bin/env bash
# tools/make-oci.sh — pack the Alpine ext4 from
# build-rootfs.sh into an OCI image bundle for
# containerd (Phase 3.4) and gVisor (Phase 3.7).
#
# Output:
#   target/bicera-runtime-<ver>.oci.tar.gz
#
# The runtime expects this image at:
#   $XDG_CACHE_HOME/bicera/containerd-images/
# (or `BICERA_CONTAINERD_IMAGE` env var pointing
# directly at a tarball the operator produced).
#
# To run end-to-end (Linux host with sudo):
#   VER=3.19.1 ./tools/build-rootfs.sh
#   sudo install -m 0755 \
#     target/bicera-rootfs-3.19-x86_64.ext4 \
#     ~/.cache/bicera/firecracker-assets/
#   VER=3.19.1 ./tools/make-oci.sh
#   ctr -n bicera images import \
#     target/bicera-runtime-3.19.oci.tar.gz
#   ctr -n bicera run --rm \
#     docker.io/library/alpine:3.19 \
#     bicera-test-id sh -c 'echo hello'
#
# ## Design
#
# The OCI Image Spec v1.1 layout has:
#
#   oci-image/
#   ├── blobs/sha256/<config-sha>      (image config JSON)
#   ├── blobs/sha256/<layer-sha>       (rootfs tar)
#   ├── blobs/sha256/<manifest-sha>    (manifest JSON)
#   ├── index.json
#   └── oci-layout
#
# The layer is an *uncompressed* tar of the ext4's
# contents (so `digest` == uncompressed SHA ==
# `diff_ids` entry). The runtime (`ctr images
# import`) handles the gzip compression on the
# receiving end if the storage driver wants it.
#
# ## Future work
#
# v0.2: the runtime can use the maintainer-built
# ext4 directly (no Docker Hub pull). Phase 3.7
# (gVisor) will reuse this script — `runsc` runs an
# OCI bundle, so the same `*.oci.tar.gz` is the
# gVisor rootfs.
#
# v0.3: sign the bundle (cosign / sigstore). Not
# in scope for v0.1.

set -euo pipefail

VER="${VER:-3.19.1}"
ARCH="${ARCH:-x86_64}"
ASSETS_DIR="${ASSETS_DIR:-$HOME/.cache/bicera/firecracker-assets}"
OUT_DIR="${OUT_DIR:-target}"
ROOTFS_NAME="bicera-rootfs-3.19-${ARCH}.ext4"
OCI_NAME="bicera-runtime-${VER}"
WORK="$(mktemp -d)"
trap "rm -rf '$WORK'" EXIT

mkdir -p "$OUT_DIR"

# ---------------------------------------------------------------------
# 1. Locate the ext4.
# ---------------------------------------------------------------------
ROOTFS_PATH="$ASSETS_DIR/$ROOTFS_NAME"
if [ ! -f "$ROOTFS_PATH" ]; then
  echo "error: $ROOTFS_PATH not found" >&2
  echo "  run tools/build-rootfs.sh first (Phase 3.3)." >&2
  exit 1
fi
ROOTFS_SHA="$(sha256sum "$ROOTFS_PATH" | awk '{print $1}')"
echo "==> ext4: $ROOTFS_PATH (sha256=$ROOTFS_SHA)"

# ---------------------------------------------------------------------
# 2. Build the layer tar.
# ---------------------------------------------------------------------
LAYER_PATH="$WORK/layer.tar"
LAYER_DIR="$WORK/mnt"
mkdir -p "$LAYER_DIR"
echo "==> mounting ext4 → $LAYER_DIR"
sudo mount "$ROOTFS_PATH" "$LAYER_DIR"
echo "==> tarring rootfs contents (uncompressed)"
sudo tar -cf "$LAYER_PATH" -C "$LAYER_DIR" .
sudo umount "$LAYER_DIR"
LAYER_SIZE=$(stat -c %s "$LAYER_PATH")
LAYER_SHA="$(sha256sum "$LAYER_PATH" | awk '{print $1}')"
echo "    layer: $LAYER_PATH (sha256=$LAYER_SHA, $LAYER_SIZE bytes)"

# ---------------------------------------------------------------------
# 3. Build the config JSON.
# ---------------------------------------------------------------------
# The image's default Cmd is /bin/sh (BusyBox in the
# Alpine minirootfs). The runtime invokes commands
# via `ctr run ... sh -c '<cmd>'`, so the runtime
# supplies the shell line; the image config just
# needs a valid default + PATH.
CONFIG_PATH="$WORK/config.json"
cat > "$CONFIG_PATH" <<EOF
{
  "architecture": "amd64",
  "os": "linux",
  "config": {
    "Cmd": ["/bin/sh"],
    "Env": [
      "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    ]
  },
  "rootfs": {
    "type": "layers",
    "diff_ids": ["sha256:$LAYER_SHA"]
  }
}
EOF
CONFIG_SHA="$(sha256sum "$CONFIG_PATH" | awk '{print $1}')"
CONFIG_SIZE=$(stat -c %s "$CONFIG_PATH")
echo "    config: $CONFIG_PATH (sha256=$CONFIG_SHA, $CONFIG_SIZE bytes)"

# ---------------------------------------------------------------------
# 4. Build the manifest JSON.
# ---------------------------------------------------------------------
MANIFEST_PATH="$WORK/manifest.json"
cat > "$MANIFEST_PATH" <<EOF
{
  "schemaVersion": 2,
  "config": {
    "mediaType": "application/vnd.oci.image.config.v1+json",
    "digest": "sha256:$CONFIG_SHA",
    "size": $CONFIG_SIZE
  },
  "layers": [
    {
      "mediaType": "application/vnd.oci.image.layer.v1.tar",
      "digest": "sha256:$LAYER_SHA",
      "size": $LAYER_SIZE
    }
  ]
}
EOF
MANIFEST_SHA="$(sha256sum "$MANIFEST_PATH" | awk '{print $1}')"
MANIFEST_SIZE=$(stat -c %s "$MANIFEST_PATH")
echo "    manifest: $MANIFEST_PATH (sha256=$MANIFEST_SHA, $MANIFEST_SIZE bytes)"

# ---------------------------------------------------------------------
# 5. Lay out the OCI bundle directory.
# ---------------------------------------------------------------------
OCI_DIR="$WORK/oci"
mkdir -p "$OCI_DIR/blobs/sha256"
cp "$LAYER_PATH"    "$OCI_DIR/blobs/sha256/$LAYER_SHA"
cp "$CONFIG_PATH"   "$OCI_DIR/blobs/sha256/$CONFIG_SHA"
cp "$MANIFEST_PATH" "$OCI_DIR/blobs/sha256/$MANIFEST_SHA"

cat > "$OCI_DIR/index.json" <<EOF
{
  "schemaVersion": 2,
  "manifests": [
    {
      "mediaType": "application/vnd.oci.image.manifest.v1+json",
      "digest": "sha256:$MANIFEST_SHA",
      "size": $MANIFEST_SIZE
    }
  ]
}
EOF

cat > "$OCI_DIR/oci-layout" <<'EOF'
{"imageLayoutVersion":"1.0.0"}
EOF

# ---------------------------------------------------------------------
# 6. Tar the bundle.
# ---------------------------------------------------------------------
OUT_PATH="$OUT_DIR/$OCI_NAME.oci.tar.gz"
echo "==> tarring OCI bundle → $OUT_PATH"
tar -czf "$OUT_PATH" -C "$OCI_DIR" .
BUNDLE_SHA="$(sha256sum "$OUT_PATH" | awk '{print $1}')"
echo "    bundle: $OUT_PATH (sha256=$BUNDLE_SHA)"

# ---------------------------------------------------------------------
# 7. Print the install + import instructions.
# ---------------------------------------------------------------------
echo
echo "Done."
echo "  OCI bundle   : $OUT_PATH"
echo "  ext4 source  : $ROOTFS_PATH"
echo "  layer sha    : $LAYER_SHA"
echo "  config sha   : $CONFIG_SHA"
echo "  manifest sha : $MANIFEST_SHA"
echo
echo "Install + import into containerd:"
echo "  install -m 0644 $OUT_PATH $ASSETS_DIR/"
echo "  ctr -n bicera images import $ASSETS_DIR/$(basename $OUT_PATH)"
echo
echo "Run a one-shot command:"
echo "  ctr -n bicera run --rm docker.io/library/alpine:3.19 \\"
echo "    bicera-test-id sh -c 'echo hello'"
echo
echo "Or use the runtime's containerd backend:"
echo "  cargo run -p bicera-cli -- runtime run --program /bin/true"
