#!/usr/bin/env bash
# Fetch every comment and reply of GitHub discussions as JSON Lines (read-only).
#
# Usage: tools/fetch-gh-discussions.sh OWNER/REPO NUMBER...
# Output: data/raw/github/<repo>-<number>.jsonl, one object per comment or reply:
#   {id, url, parent_id (null for top-level comments), author (login),
#    createdAt, updatedAt, body}
#
# Uses the authenticated `gh` CLI (GraphQL). Pages through top-level comments
# (100 per page) and through each comment's replies (100 per page).
# Exits non-zero if the fetched top-level count differs from the API total.
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "usage: $0 OWNER/REPO NUMBER..." >&2
  exit 2
fi

repo="$1"; shift
owner="${repo%%/*}"
name="${repo#*/}"
if [ -z "$owner" ] || [ -z "$name" ] || [ "$owner" = "$repo" ]; then
  echo "error: repo must be OWNER/REPO, got '$repo'" >&2
  exit 2
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
outdir="$root/data/raw/github"
mkdir -p "$outdir"

REC='def rec(p): {id: .id, url: .url, parent_id: p, author: (.author.login // null),
  createdAt: .createdAt, updatedAt: .updatedAt, body: .body};'

COMMENTS_QUERY='query($owner:String!,$name:String!,$number:Int!,$after:String){
  repository(owner:$owner,name:$name){
    discussion(number:$number){
      title url
      comments(first:100, after:$after){
        totalCount
        pageInfo{hasNextPage endCursor}
        nodes{
          id url body createdAt updatedAt author{login}
          replies(first:100){
            totalCount
            pageInfo{hasNextPage endCursor}
            nodes{ id url body createdAt updatedAt author{login} }
          }
        }
      }
    }
  }
}'

REPLIES_QUERY='query($id:ID!,$after:String){
  node(id:$id){
    ... on DiscussionComment {
      replies(first:100, after:$after){
        totalCount
        pageInfo{hasNextPage endCursor}
        nodes{ id url body createdAt updatedAt author{login} }
      }
    }
  }
}'

check_rate() {
  local info remaining reset now wait
  info="$(gh api graphql -f query='query{ rateLimit{ remaining resetAt } }' --jq '.data.rateLimit')"
  remaining="$(printf '%s' "$info" | jq -r '.remaining')"
  if [ "$remaining" -lt 300 ]; then
    reset="$(printf '%s' "$info" | jq -r '.resetAt')"
    now="$(date -u +%s)"
    wait=$(( $(date -u -d "$reset" +%s) - now + 5 ))
    [ "$wait" -lt 5 ] && wait=5
    echo "rate limit low ($remaining left); sleeping ${wait}s until reset" >&2
    sleep "$wait"
  fi
}

fetch_one() {
  local num="$1"
  local out="$outdir/${name}-${num}.jsonl"
  local tmp; tmp="$(mktemp "$outdir/.${name}-${num}.XXXXXX")"
  local after="" page has_next args=() title url total
  local extra="$tmp.more"

  : > "$extra"
  while :; do
    args=(-F owner="$owner" -F name="$name" -F number="$num")
    if [ -n "$after" ]; then args+=(-f after="$after"); else args+=(-F after=null); fi
    page="$(gh api graphql "${args[@]}" -f query="$COMMENTS_QUERY")"
    if [ -z "$after" ]; then
      title="$(printf '%s' "$page" | jq -r '.data.repository.discussion.title')"
      url="$(printf '%s' "$page" | jq -r '.data.repository.discussion.url')"
      total="$(printf '%s' "$page" | jq -r '.data.repository.discussion.comments.totalCount')"
      echo "#$num \"$title\" $url top-level=$total" >&2
    fi
    printf '%s' "$page" | jq -c "$REC"'.data.repository.discussion.comments.nodes[]
      | (rec(null)), (.replies.nodes[]? | rec(.id))' >> "$tmp"
    # Comments whose replies run past the first page: remember (id, cursor).
    printf '%s' "$page" | jq -r '.data.repository.discussion.comments.nodes[]
      | select(.replies.pageInfo.hasNextPage) | "\(.id) \(.replies.pageInfo.endCursor)"' >> "$extra"
    has_next="$(printf '%s' "$page" | jq -r '.data.repository.discussion.comments.pageInfo.hasNextPage')"
    [ "$has_next" = "true" ] || break
    after="$(printf '%s' "$page" | jq -r '.data.repository.discussion.comments.pageInfo.endCursor')"
    check_rate
  done

  # Second pass: replies beyond the first 100 per comment.
  local cid rcur rpage rnext
  while read -r cid rcur; do
    [ -n "$cid" ] || continue
    while :; do
      check_rate
      rpage="$(gh api graphql -F id="$cid" -f after="$rcur" -f query="$REPLIES_QUERY")"
      printf '%s' "$rpage" | jq -c --arg pid "$cid" "$REC"'.data.node.replies.nodes[] | rec($pid)' >> "$tmp"
      rnext="$(printf '%s' "$rpage" | jq -r '.data.node.replies.pageInfo.hasNextPage')"
      [ "$rnext" = "true" ] || break
      rcur="$(printf '%s' "$rpage" | jq -r '.data.node.replies.pageInfo.endCursor')"
    done
  done < "$extra"

  # Verify counts against the API totals.
  local got_top got_replies
  got_top="$(jq -c 'select(.parent_id == null)' "$tmp" | wc -l)"
  got_replies="$(jq -c 'select(.parent_id != null)' "$tmp" | wc -l)"
  rm -f "$extra"
  if [ "$got_top" -ne "$total" ]; then
    echo "error: #$num fetched $got_top top-level comments, API total is $total" >&2
    rm -f "$tmp"
    return 1
  fi
  echo "#$num ok: top-level=$got_top replies=$got_replies total_objects=$((got_top + got_replies))" >&2
  mv "$tmp" "$out"
  echo "wrote $out" >&2
}


for num in "$@"; do
  case "$num" in
    ''|*[!0-9]*) echo "error: discussion number must be an integer, got '$num'" >&2; exit 2 ;;
  esac
  check_rate
  fetch_one "$num"
done
