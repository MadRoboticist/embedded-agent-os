# Local Agent OS install (Jetson TX1) — CLI only

The agent is the primary system and starts automatically on boot (command line).
You can interrupt it while it is loading to drop to a normal shell for maintenance.

## Install
```bash
curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install-agent-os.sh | bash
sudo reboot
```

## Skip during boot (what you asked for)
While it is loading you can stop it from entering the Agent OS:

1. **Keypress** — on the console, press any key during the 8-second countdown.
2. **Another TTY** — Ctrl+Alt+F2 (or F3…), log in, then:
   ```bash
   sudo systemctl stop agent-os
   ```
3. **Permanent skip flag** (create before reboot or from another TTY):
   ```bash
   sudo touch /opt/agent-os/SKIP_AGENT
   ```
   Remove the file and reboot (or `systemctl start agent-os`) to enter the agent again.

After skipping you have a normal command-line login so you can `git pull`, edit files, etc.

## Run / re-enter the agent
```bash
sudo systemctl start agent-os
# or directly:
cd /opt/agent-os && python3 os_agent.py
```

## Full rescue (disable auto-start)
```bash
sudo rescue-agent-os
sudo reboot
```

## Notes
- CLI only. No GUI is started.
- Set `XAI_API_KEY` or `~/.xai_key` for Grok fallback.
- Local TinyLLM needs Jetson-compatible PyTorch.
