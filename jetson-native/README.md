# Native install on Jetson TX1 (CLI)

CLI-only path. The agent runs in the terminal. No GUI takeover.

## Install
```bash
curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install-agent-os.sh | bash
```

## Run
```bash
cd /opt/agent-os && python3 os_agent.py
```

## Rescue
```bash
sudo rescue-agent-os && sudo reboot
```

See `README-agent-os.md` for full details.

## Robot base (Mega 2560 on USB)

`agent_server.py` starts `robot_service.py`, which keeps the USB heartbeat to the Mega running. The firmware is in `robot-base-controller`, and must be flashed first (`fw` 2).

- **E-STOP** is in the top bar of the web UI on every tab. It reports failure unless the Mega confirms it. It depends on Wi-Fi and the TX1, so keep a physical way to cut power.
- **Xbox connected:** Share hands control to the agent. Moving a stick takes it back.
- **No Xbox:** press Arm in the Robot panel (Controls tab on a phone) and keep that page open. The base stops if the page is silent for 3 seconds.
- **Chat:** "drive forward", "turn left for 2 seconds", "back up", "stop" and "e-stop" run directly, without the language model. Motions last at most 3 seconds.
- Nothing checks for obstacles.

| Variable | Default | Meaning |
| --- | --- | --- |
| `ROBOT_BASE` | 1 | 0 disables the robot base |
| `ROBOT_PORT` | found automatically | needed if the Mega is a `ttyUSB` device |
| `ROBOT_MAX_SPEED` | 30 | full speed for agent commands, at most 60 |
| `ROBOT_DIAL` | 0 | wheelbase speed dial, at most 14 |

Starting the agent opens the port, which resets the Mega. Xbox control pauses for about 2 seconds.

Test without hardware: `python3 jetson-native/test_robot_service.py`
