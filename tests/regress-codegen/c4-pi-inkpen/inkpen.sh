# Which Inkpen the run uses. Source it: it sets RG_INKPEN (the src/index.ts given to pi) and INKPEN_VER (for meta.json).
#   RG_INKPEN       a src/index.ts to use as it is (for example a branch being tried)
#   otherwise the commit RG_INKPEN_REF (default origin/main, after a fetch) of the clone RG_INKPEN_REPO, in its own
#   worktree RG_INKPEN_DIR/inkpen-<commit> with its npm packages: the clone itself is not touched.
RG_INKPEN_REPO=${RG_INKPEN_REPO:-F:/GitHub/inkpen}
RG_INKPEN_REF=${RG_INKPEN_REF:-origin/main}
RG_INKPEN_DIR=${RG_INKPEN_DIR:-F:/Claude-Data/F--GitHub-Inference/regress-codegen/inkpen}

if [ -z "${RG_INKPEN:-}" ]; then
	git -C "$RG_INKPEN_REPO" fetch -q origin
	_sha=$(git -C "$RG_INKPEN_REPO" rev-parse --short=7 "$RG_INKPEN_REF^{commit}")
	_dir="$RG_INKPEN_DIR/inkpen-$_sha"
	if [ ! -f "$_dir/.ready" ]; then
		mkdir -p "$RG_INKPEN_DIR"
		[ -e "$_dir/.git" ] || git -C "$RG_INKPEN_REPO" worktree add -q --detach "$_dir" "$_sha"
		(cd "$_dir" && npm ci --no-audit --no-fund >/dev/null 2>&1)
		touch "$_dir/.ready"
	fi
	RG_INKPEN="$_dir/src/index.ts"
fi
[ -f "$RG_INKPEN" ] || { echo "Inkpen not found: $RG_INKPEN" >&2; exit 1; }
_top=$(cd "$(dirname "$RG_INKPEN")/.." && pwd)
INKPEN_VER="$(node -p 'JSON.parse(require("fs").readFileSync(0)).version' < "$_top/package.json") $(git -C "$_top" rev-parse --short=7 HEAD)$(git -C "$_top" diff --quiet HEAD || echo ' + local changes')"
