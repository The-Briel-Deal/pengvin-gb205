#!/usr/bin/env bash
set -euo pipefail

src=$(realpath -e "${1:?linux source tree}")
out=${2:?output .ko path}
headers=$(realpath -e "${3:-/lib/modules/$(uname -r)/build}")
here=$(realpath -e "$(dirname "$0")")
patches=("$here"/nouveau{,-pages,-queue,-copies,-clocks,-l2,-beside,-page-switch,-page-waits,-page-order,-page-faults,-page-refs,-preempt,-card-memory,-ram-in-l2,-evict,-own-room,-flush,-finished,-zcull,-ring,-falcon-dma,-explicit-flips,-window-lut}.patch)
# The launcher reads this from the running module, to tell whether it is made of the same patches as its own. Only what
# changes the module counts, so a change to this script asks nobody to build it again.
version=$(sha256sum "$here/nouveau.sed" "${patches[@]}" | cut -c-64 | LC_ALL=C sort | sha256sum | cut -c-64)${5:+-$5}
case ${5:-} in
    ad103-hdmi)
        printf '%s\n' 'Experimental HDMI support. Hardware testing was limited to one RTX 4070 Ti SUPER and Philips UHDTV.' \
            'Use a separate module and boot entry. Keep the standard Nouveau build available.' >&2
        patches+=("$here/ad103-hdmi.patch")
        ;;
    gb206-r580)
        patches+=("$here/gb206-r580.patch")
        version+=-$(sha256sum <"$here/gb206-r580.patch" | cut -c-64)
        ;;
    gb205-r580)
        patches+=("$here"/gb20{6,5}-r580.patch)
        version+=-$(cat "$here"/gb20{6,5}-r580.patch | sha256sum | cut -c-64)
        ;;
    queued-moves) patches+=("$here/nouveau-moves.patch") ;;
    "") ;;
    *) printf 'unknown Nouveau profile: %s\n' "$5" >&2; exit 2 ;;
esac
module=drivers/gpu/drm/nouveau
uapi=include/uapi/drm
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

tar -C "$src" --exclude='*.o' --exclude='*.ko' --exclude='*.cmd' --exclude='*.mod*' \
    -cf - "$module" "$uapi/nouveau_drm.h" | tar -C "$work" -xf -
git -C "$work" apply "${patches[@]}"
sed -i -f "$here/nouveau.sed" "$work/$module/nouveau_drm.c" "$work/$module/nouveau_sched.c"
grep -q '\.show_fdinfo = nouveau_show_fdinfo' "$work/$module/nouveau_drm.c" || {
    echo 'nouveau_drm.c has no nouveau_drm_postclose to put the fdinfo hook beside' >&2
    exit 1
}
grep -q 'dma_fence_wait(done_fence, false)' "$work/$module/nouveau_sched.c" || {
    echo 'nouveau_sched.c has no wait for a synchronous bind that a signal cannot cut short' >&2
    exit 1
}
echo "MODULE_VERSION(\"$version\");" >>"$work/$module/nouveau_drm.c"
echo '#include <drm/drm.h>' >"$work/$uapi/drm.h"
ln -s "$work/include/uapi" "$work/$module/uapi"
llvm=()
grep -qx 'CONFIG_CC_IS_CLANG=y' "$headers/.config" && llvm=(LLVM=1)
make -C "$headers" M="$work/$module" "${llvm[@]}" -j"${4:-4}" modules
strip=strip
((${#llvm[@]})) && strip=llvm-strip
"$strip" --strip-debug "$work/$module/nouveau.ko"
install -m 644 "$work/$module/nouveau.ko" "$out"
