# Agent OS (Jetson TX1) — 4-pane CLI

> This is the older command-line agent in `/opt/agent-os`. The agent that runs on Twisty today, with the web page on port 8888, is a different program: [README.md](README.md). Nothing here is needed for it.

Boots into a tmux split screen:

1. **Agent output** — everything the agent says and logs
2. **Your input** — type commands here
3. **Task queue** — pending tasks
4. **Current running task** — what is executing now

All useful activity is logged to `/opt/agent-os/logs/`.

## Install
```bash
curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install-agent-os.sh | bash
sudo reboot
```

## Skip during boot
- Press any key in the 8-second window, or
- `Ctrl+Alt+F2` then `sudo systemctl stop agent-os`, or
- `sudo touch /opt/agent-os/SKIP_AGENT` (remove later to re-enable)

## Commands (in the input pane)
`help` · `status` · `observe` · `goal <text>` · `queue <task>` · `agent <goal>` · `chat <query>` · `pushlogs` · `quit`

## Push logs to the repo
```bash
/opt/agent-os/push-logs.sh
```
Pushes to the `logs` branch (requires git credentials on the TX1).
You can also type `pushlogs` inside the agent.

## Rescue
```bash
sudo rescue-agent-os && sudo reboot
```
