#!/usr/bin/env bash
# Point Docker Hub tags at image digests: all of them, or none.
#
#   move_image_tags.sh [--older=skip|fail|allow] REPO REVISION TAG=sha256:DIGEST...
#
# REVISION is the commit the images were built from (their
# org.opencontainers.image.revision label). Used by build-docker.yml (publish)
# and promote-cuda-image.yml; tests/test_move_image_tags.py runs it against a
# stand-in registry.
#
# - Every source digest must exist before any tag moves.
# - A tag that already holds an image built from a LATER commit (one that has
#   REVISION as an ancestor) is newer than this run. With --older=skip (the
#   default: a publish that lost the race) nothing moves and the script exits
#   0; with --older=fail nothing moves and it exits 3; --older=allow moves it
#   anyway (a deliberate rollback). Runs of one ref publish one at a time (the
#   workflow's concurrency group), so this check and the writes are not
#   interleaved with another publish of the same tags. The check needs the
#   commit history (checkout with fetch-depth: 0): a shallow clone, or a tag
#   whose image's commit is not in the history, fails closed (exit 1, nothing
#   moved) rather than guess, unless --older=allow.
# - Each tag is written on its own and read back. If a write or a read-back
#   fails, every tag already moved is put back on the digest it held before,
#   and the script fails.
set -euo pipefail

older=skip
case "${1:-}" in
--older=skip | --older=fail | --older=allow)
    older=${1#--older=}
    shift
    ;;
--older=*)
    echo "::error::--older must be skip, fail or allow" >&2
    exit 2
    ;;
esac
if [ $# -lt 3 ]; then
    echo "usage: $0 [--older=skip|fail|allow] REPO REVISION TAG=sha256:DIGEST..." >&2
    exit 2
fi
repo=$1
revision=$2
shift 2
if ! [[ "$revision" =~ ^[0-9a-f]{40}$ ]]; then
    echo "::error::REVISION must be a full commit sha, not '$revision'" >&2
    exit 2
fi

tags=()
want=()
for pair in "$@"; do
    tag=${pair%%=*}
    digest=${pair#*=}
    if ! [[ "$tag" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]]; then
        echo "::error::bad tag '$tag'" >&2
        exit 2
    fi
    if ! [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
        echo "::error::bad digest for $tag: '$digest'" >&2
        exit 2
    fi
    tags+=("$tag")
    want+=("$digest")
done

# What REF (a tag, or @digest) holds: prints its digest, or nothing when the
# tag does not exist. Any other registry error fails the script.
held() {
    local ref=$1 out err
    err=$(mktemp)
    if out=$(docker buildx imagetools inspect "$ref" --format '{{json .Manifest.Digest}}' 2> "$err"); then
        rm -f "$err"
        out=$(printf '%s' "$out" | tr -d '"[:space:]')
        if ! [[ "$out" =~ ^sha256:[0-9a-f]{64}$ ]]; then
            echo "::error::could not read the digest of $ref: '$out'" >&2
            return 1
        fi
        printf '%s' "$out"
        return 0
    fi
    if grep -qi 'not found' "$err"; then
        rm -f "$err"
        return 0
    fi
    cat "$err" >&2
    rm -f "$err"
    return 1
}

# The commit a tag's image was built from (its revision label), or nothing.
built_from() {
    local out
    out=$(docker buildx imagetools inspect "$repo:$1" \
        --format '{{ index .Image.Config.Labels "org.opencontainers.image.revision" }}' 2> /dev/null) || true
    out=$(printf '%s' "$out" | tr -d '"[:space:]')
    if [[ "$out" =~ ^[0-9a-f]{40}$ ]]; then printf '%s' "$out"; fi
}

for i in "${!tags[@]}"; do
    src=$(held "$repo@${want[$i]}")
    if [ "$src" != "${want[$i]}" ]; then
        echo "::error::$repo@${want[$i]} is not in the registry" >&2
        exit 1
    fi
done

if [ "$older" != allow ]; then
    if [ "$(git rev-parse --is-shallow-repository)" != false ]; then
        echo "::error::the commit history is shallow: fetch it all (fetch-depth: 0) to compare commits" >&2
        exit 1
    fi
    if ! git cat-file -e "$revision^{commit}" 2> /dev/null; then
        echo "::error::$revision is not in the commit history" >&2
        exit 1
    fi
fi

before=()
for i in "${!tags[@]}"; do
    before[i]=$(held "$repo:${tags[$i]}")
    if [ -z "${before[$i]}" ] || [ "${before[$i]}" = "${want[$i]}" ]; then
        continue
    fi
    [ "$older" = allow ] && continue
    prev=$(built_from "${tags[$i]}")
    [ -z "$prev" ] || [ "$prev" = "$revision" ] && continue
    if ! git cat-file -e "$prev^{commit}" 2> /dev/null; then
        echo "::error::$repo:${tags[$i]} holds an image of $prev, which is not in the commit history: cannot tell which is newer; no tag moved" >&2
        exit 1
    fi
    if git merge-base --is-ancestor "$revision" "$prev"; then
        if [ "$older" = fail ]; then
            echo "::error::$repo:${tags[$i]} holds an image from $prev, a later commit than $revision: no tag moved" >&2
            exit 3
        fi
        echo "::notice::$repo:${tags[$i]} already holds an image from $prev, a later commit than $revision: no tag moved"
        exit 0
    fi
done

moved=()
roll_back() {
    local j got
    for j in "${moved[@]}"; do
        if [ -z "${before[$j]}" ]; then
            echo "::error::$repo:${tags[$j]} did not exist before and cannot be removed here; it now holds ${want[$j]}" >&2
            continue
        fi
        if docker buildx imagetools create --prefer-index=false -t "$repo:${tags[$j]}" "$repo@${before[$j]}" \
            && got=$(held "$repo:${tags[$j]}") && [ "$got" = "${before[$j]}" ]; then
            echo "::error::put $repo:${tags[$j]} back on ${before[$j]}" >&2
        else
            echo "::error::could not put $repo:${tags[$j]} back on ${before[$j]}" >&2
        fi
    done
}

for i in "${!tags[@]}"; do
    tag=${tags[$i]}
    # --prefer-index=false: the tag holds the built manifest itself, so it
    # carries exactly the digest that was built and checked.
    if docker buildx imagetools create --prefer-index=false -t "$repo:$tag" "$repo@${want[$i]}"; then
        moved+=("$i")
        if got=$(held "$repo:$tag") && [ "$got" = "${want[$i]}" ]; then
            echo "$repo:$tag <- ${want[$i]}"
            continue
        fi
        echo "::error::$repo:$tag reads back as '${got:-}', not ${want[$i]}" >&2
    else
        echo "::error::could not write $repo:$tag" >&2
    fi
    roll_back
    exit 1
done
