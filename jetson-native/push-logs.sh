#!/bin/bash
# Push Agent OS logs to the GitHub repo (logs/ directory on a logs branch or main).
# Requires git credentials or a deploy key / token already configured on the TX1.
set -e
LOG_DIR="/opt/agent-os/logs"
REPO_DIR="/tmp/agent-os-logs-push"
REPO_URL="https://github.com/MadRoboticist/embedded-agent-os.git"
BRANCH="logs"

echo "=== Pushing logs to repo ==="
if [ ! -d "$LOG_DIR" ]; then
    echo "No logs directory."
    exit 1
fi

rm -rf "$REPO_DIR"
git clone --depth 1 -b "$BRANCH" "$REPO_URL" "$REPO_DIR" 2>/dev/null || \
  git clone --depth 1 "$REPO_URL" "$REPO_DIR"

cd "$REPO_DIR"
git checkout -B "$BRANCH"
mkdir -p logs
cp -a "$LOG_DIR"/* logs/ 2>/dev/null || true
# Keep only recent logs to avoid huge history
find logs -type f -mtime +7 -delete 2>/dev/null || true

git add logs/
if git diff --cached --quiet; then
    echo "No new log changes."
    exit 0
fi

git -c user.email="agent-os@jetson" -c user.name="Agent OS" \
    commit -m "Agent OS logs $(date -Iseconds)"

# Push (will fail cleanly if no credentials)
if git push origin "$BRANCH"; then
    echo "Logs pushed to branch '$BRANCH'."
else
    echo "Push failed (likely missing credentials). Logs are still local in $LOG_DIR."
    exit 1
fi
