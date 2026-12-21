#!/bin/bash
# Start the interactive CLI agent
cd /opt/agent-os 2>/dev/null || cd /opt/agent 2>/dev/null || cd ~/embedded-agent-os/external/overlay/opt/agent
python3 cli_agent.py
