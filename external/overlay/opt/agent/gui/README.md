# Agent GUI

Part of the Buildroot image. Twisty's web page is another one: jetson-native/web_ui.html, on port 8888.

This is the base interface. The agent owns these files and may rewrite them
using self_os.py or improve_os.py.

- server.py — local web UI on port 8080 (keyboard + mouse via any browser)
- Started automatically at boot by S96gui

To improve the GUI:
  python3 /opt/agent/improve_os.py gui/server.py "add a map view and motor controls"
