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
- Rescue script installed to `/usr/local/bin/rescue-agent-os` and `/opt/agent-os/rescue-agent-os.sh`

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

## Rescue / return to normal Ubuntu desktop

**Always available.** You can get back to a standard Ubuntu desktop at any time.

### From a running system (if you can open a terminal or switch TTY)
```bash
sudo rescue-agent-os
# or
sudo /opt/agent-os/rescue-agent-os.sh
sudo reboot
```

### From recovery mode, single-user, or a TTY (Ctrl+Alt+F2, etc.)
```bash
curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/rescue-agent-os.sh | sudo bash
sudo reboot
```

### What the rescue script does
- Disables and stops `agent-os.service` and `agent-os-core.service`
- Sets the default target back to the normal graphical desktop
- Removes the custom `~/.xinitrc` if it points at the agent session
- Leaves the agent code in `/opt/agent-os` so you can re-install later if desired

### Getting a shell if the desktop is stuck
- Switch to another virtual terminal: **Ctrl+Alt+F2** (or F3, F4…)
- Log in with your normal username/password
- Run the rescue command above
- On Jetson TX1 you can also use the Force Recovery button + reset to enter recovery mode if needed, then boot normally and rescue.

After the rescue reboot you should see the normal Ubuntu desktop or login screen.
