# Local Agent OS install (Jetson TX1)

This installs the **Agent OS** as the primary system on the existing Ubuntu.
The agent is not a background chat service — it is the OS itself.

It boots, introduces itself to the world (starting with keyboard + monitor),
and to its local open-weights brain (TinyLLM from the adaptive bot).
Local model is preferred; Grok is used only on low confidence or when the local model is unavailable.

## Install
```bash
curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install-agent-os.sh | bash
sudo reboot
```

## What changes
- Full AdaptiveBot + OS modules installed to `/opt/agent-os`
- Custom graphical session that starts the real agent (`os_agent.py`) + web GUI + openbox
- Systemd service `agent-os.service` launches that session on boot
- Headless core service `agent-os-core.service` also runs the full agent
- Default target set to graphical

## After reboot
- The TX1 boots into the Agent OS
- Agent introduces itself and reports hardware + brain status
- Interactive commands: `status`, `observe`, `goal <text>`, `agent <goal>`, `chat <query>`, `help`
- Browser on the desktop: http://localhost:8080
- Set `XAI_API_KEY` (or `~/.xai_key`) for Grok fallback
- For the open-weights model: ensure PyTorch is installed (Jetson-specific) and optionally `models/tiny_llm.pt`

## TX2 as dedicated brain
You can run the adaptive LLM bot on the TX2 and point the TX1 agent at it later (or share the model files).
The local-first design already prefers the open-weights model.

## Uninstall / return to normal Ubuntu desktop
```bash
sudo systemctl disable agent-os.service agent-os-core.service
sudo systemctl set-default graphical.target
# then log in normally or start the regular desktop
```
