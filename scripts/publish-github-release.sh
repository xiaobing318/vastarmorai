#!/usr/bin/env bash
# Only run from the trusted checkout. Never execute code from a downloaded artifact.
set -euo pipefail
fail() { printf '%s\n' "$*" >&2; exit 1; }

[[ $# == 4 ]] || fail 'Expected tag, tag object ID, source commit and artifacts directory'
tag=$1
object=$2
commit=$3
directory=$4
repository=${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
check_tag() {
  python3 -I -B "$scripts/release-target.py" "$tag" "$object" "$commit"
}

check_tag
version=${tag#vastarmorai-v}
title="vastarmorai $version"
notes="Windows x64 请选择 MSI，Linux x64 请选择 DEB。安装前请对照 SHA256SUMS 校验下载文件。增量更新由应用自动选择。未提供数字签名，同源摘要只能校验完整性，无法独立证明发布者身份。构建提交 $commit。"
cd -- "$directory"
local_assets=$(python3 -I -B "$scripts/release-packages.py" verify . "$tag" "$commit")
expected=$(LC_ALL=C sort <<< "$local_assets")

releases="repos/$repository/releases"
find_release_id() {
  gh api graphql -f owner="${repository%/*}" -f repo="${repository#*/}" -f tag="$tag" \
    -f query='query($owner:String!, $repo:String!, $tag:String!) {
      repository(owner:$owner, name:$repo) { release(tagName:$tag) { databaseId } }
    }' --jq '.data.repository.release.databaseId // empty'
}

release_id=$(find_release_id)
if [[ -z $release_id ]]; then
  check_tag
  gh release create "$tag" --repo "$repository" --verify-tag --draft --title "$title" \
    --notes "$notes"
  release_id=$(find_release_id)
fi
[[ $release_id =~ ^[0-9]+$ ]] || fail "Expected exactly one release for $tag"
release="$releases/$release_id"

asset_checksums() {
  # Unexpected or incomplete assets must not pass final validation.
  gh api --paginate "$release/assets?per_page=100" --jq '
    .[] | (if .state == "uploaded" then (.digest // "unknown") else .state end)
    as $digest | "\($digest | ltrimstr("sha256:"))  \(.name)"' | LC_ALL=C sort
}

check_draft() {
  check_tag
  [[ $(gh api "$release" --jq '[.draft, .tag_name] | map(tostring) | join("/")') == "true/$tag" ]] \
    || fail "Release $tag is no longer the expected draft"
}

remote=$(asset_checksums)
release_state=$(gh api "$release" --jq '[.draft, .prerelease, .tag_name] | map(tostring) | join("/")')
case $release_state in
  "false/false/$tag")
    [[ $remote == "$expected" ]] || fail "Published assets differ from this build for $tag"
    printf 'Verified existing published assets for %s\n' "$tag"
    exit 0
    ;;
  "true/false/$tag"|"true/true/$tag") ;;
  *) fail "Unexpected release state for $tag" ;;
esac

# Validate every existing name before any write, and delete only by verified asset ID.
while true; do
  obsolete=$(python3 -I -B "$scripts/release-packages.py" obsolete . "$tag" "$release_id")
  [[ -n $obsolete ]] || break
  [[ $obsolete =~ ^[0-9]+$ ]] || fail "Invalid obsolete asset ID"
  check_draft
  gh api --method DELETE "$releases/assets/$obsolete"
done

# Upload the two indexes before deltas so an interrupted upload remains recoverable.
while read -r digest name; do
  if grep -Fxq -- "$digest  $name" <<< "$remote"; then
    continue
  fi
  check_draft
  gh release upload "$tag" "$name" --repo "$repository" --clobber
done <<< "$local_assets"

remote=$(asset_checksums)
[[ $remote == "$expected" ]] || fail "Release assets did not match the expected SHA-256 digests for $tag"
check_draft
gh release edit "$tag" --repo "$repository" --title "$title" --notes "$notes" --draft=false --prerelease=false --latest=false
