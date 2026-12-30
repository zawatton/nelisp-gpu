#!/bin/sh
# Copy the tarballs and recipes into nelix's default local registry, with an
# absolute source address so that they install from any directory.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
data=${XDG_DATA_HOME:-$HOME/.local/share}/nelix
case $data in *[!A-Za-z0-9/._-]*) echo "unsupported characters in $data" >&2; exit 1 ;; esac
"$root/tools/make-recipe"
mkdir -p "$data/registry/packages/nelisp" "$data/registry/dist"
for recipe in "$root"/registry/packages/nelisp/*.el; do
    name=$(basename "$recipe" .el)
    tarball=$(sed -n 's|.*"file://dist/\([^"]*\)".*|\1|p' "$recipe" | head -n 1)
    [ -n "$tarball" ] || { echo "no local tarball in $recipe" >&2; exit 1; }
    cp "$root/dist/$tarball" "$data/registry/dist/$tarball"
    sed "s|file://dist/|file://$data/registry/dist/|" "$recipe" >"$data/registry/packages/nelisp/$name.el.new"
    mv "$data/registry/packages/nelisp/$name.el.new" "$data/registry/packages/nelisp/$name.el"
    echo "registered $name"
done
