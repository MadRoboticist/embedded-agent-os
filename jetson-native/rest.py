#!/usr/bin/env python3
"""
Whether he sleeps. Everything that rests meanwhile asks here; agent_server.py puts him to sleep and wakes him.

Asleep, he only listens for the wake-up phrase ("Twisty, wake up") and trains. His cameras are closed, the object detector and
the nets for faces and his map leave the memory, and he doesn't move by himself. "Twisty stop" and "emergency stop" work as always,
and so do the joystick and the Xbox: they don't go through the TX1.
After a start he is awake.

Python 3.6 compatible. Test: test_rest.py
"""
import threading

_ASLEEP = threading.Event()
NOTE = "Asleep, so his cameras are off."


def asleep():
    return _ASLEEP.is_set()


def sleep():
    _ASLEEP.set()


def wake():
    _ASLEEP.clear()
