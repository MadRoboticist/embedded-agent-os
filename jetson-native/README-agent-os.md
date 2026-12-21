# Local Agent OS install (Jetson TX1) — CLI only

The agent runs in the **command line**. No GUI is started or forced.
It introduces itself, uses the local open-weights model when available,
and falls back to Grok only on low confidence.

## Install
```bash
curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install-agent-os.sh | bash
```

The system boots to a normal multi-user login shell. The agent is **not** auto-started.

## Run the agent
```bash
cd /opt/agent-os
python3 os_agent.py
```

Commands inside the agent: `help`, `status`, `observe`, `goal <text>`, `agent <goal>`, `chat <query>`, `quit`.

Optional background service (logs only):
```bash
sudo systemctl start agent-os
journalctl -u agent-os -f
```

## Rescue — back to plain command line
```bash
sudo rescue-agent-os
sudo reboot
```

Or from any TTY:
```bash
curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/rescue-agent-os.sh | sudo bash
sudo reboot
```

This stops/disables the agent services and leaves you at a normal login prompt. No desktop is involved.

## Notes
- Set `XAI_API_KEY` or `~/.xai_key` for Grok fallback.
- Local TinyLLM needs a Jetson-compatible PyTorch + optional `models/tiny_llm.pt`.
- GUI is intentionally disabled until the agent can create and manage one properly.
