#!/usr/bin/env bash
# ╔══════════════════════════════════════════════════════════╗
# ║  Cursor Agent Transcript Watcher                        ║
# ║                                                         ║
# ║  Streams agent activity (thinking, tool calls, results) ║
# ║  to your terminal in real-time. Auto-detects project.   ║
# ║                                                         ║
# ║  Usage:                                                 ║
# ║    bash scripts/watch_agents.sh                         ║
# ║    bash scripts/watch_agents.sh /path/to/transcripts    ║
# ╚══════════════════════════════════════════════════════════╝

set -euo pipefail

# Auto-detect transcript dir from the project root
auto_detect_transcript_dir() {
    local project_root
    project_root="$(cd "$(dirname "$0")/.." && pwd)"

    # Cursor stores transcripts at ~/.cursor/projects/<mangled-path>/agent-transcripts/
    # The mangled path replaces / with -
    local mangled
    mangled=$(echo "$project_root" | sed 's|^/||; s|[/_]|-|g')

    local candidate="$HOME/.cursor/projects/$mangled/agent-transcripts"
    if [ -d "$candidate" ]; then
        echo "$candidate"
        return 0
    fi

    # Fallback: search for any matching dir
    for dir in "$HOME"/.cursor/projects/*/agent-transcripts; do
        if [ -d "$dir" ]; then
            echo "$dir"
            return 0
        fi
    done

    return 1
}

TRANSCRIPT_DIR="${1:-$(auto_detect_transcript_dir 2>/dev/null || echo "")}"

if [ -z "$TRANSCRIPT_DIR" ] || [ ! -d "$TRANSCRIPT_DIR" ]; then
    echo "Could not find transcript directory."
    echo "Usage: $0 [/path/to/agent-transcripts]"
    echo ""
    echo "Known locations:"
    ls -d "$HOME"/.cursor/projects/*/agent-transcripts 2>/dev/null | while read -r d; do
        count=$(ls "$d"/*.txt 2>/dev/null | wc -l)
        echo "  $d ($count transcripts)"
    done
    exit 1
fi

current_file=""
tail_pid=""

cleanup() {
    [ -n "$tail_pid" ] && kill "$tail_pid" 2>/dev/null
    echo ""
    echo "Stopped watching."
    exit 0
}
trap cleanup INT TERM

# Header
project_name=$(basename "$(dirname "$TRANSCRIPT_DIR")" | sed 's/home-[^-]*-//; s/-/\//g')
transcript_count=$(ls "$TRANSCRIPT_DIR"/*.txt 2>/dev/null | wc -l)

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Cursor Agent Transcript Watcher                        ║"
echo "╠══════════════════════════════════════════════════════════╣"
printf "║  Project: %-45s ║\n" "$project_name"
printf "║  Transcripts: %-41s ║\n" "$transcript_count on disk"
echo "║  Press Ctrl+C to stop                                   ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

while true; do
    newest=$(ls -t "$TRANSCRIPT_DIR"/*.txt 2>/dev/null | head -1)

    if [ -z "$newest" ]; then
        sleep 2
        continue
    fi

    if [ "$newest" != "$current_file" ]; then
        if [ -n "$tail_pid" ]; then
            kill "$tail_pid" 2>/dev/null
            wait "$tail_pid" 2>/dev/null
            echo ""
            echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
            echo "  ▶ New conversation detected"
            echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        fi

        current_file="$newest"
        short_id=$(basename "$newest" .txt)
        echo "▶ Tailing: ${short_id:0:8}...  ($(date '+%H:%M:%S'))"
        echo ""

        tail -f "$current_file" &
        tail_pid=$!
    fi

    sleep 2
done
