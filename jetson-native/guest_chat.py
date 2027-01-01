#!/usr/bin/env python3
"""The chat for guests: people who opened him in Robolink with the guest password. They talk with him, and that is all.

It is a way of its own, not the usual chat with some of it forbidden: what a guest writes never reaches the parts that carry out what
is said (moving, following, music, sleep, his map, names, lessons, web searches, APIs). It goes to the language model, and the answer
goes back to the guest as words. So whatever the message says, or gets the model to say, nothing is done. robot_language.py is only asked
whether it was an order, to say that he takes none.

Guests may ask what he sees, what is around him and what he is doing: they see his cameras and his map anyway. Nothing of it is kept, learned from or said
aloud, and who the people are that he recognizes is not told. robolink_door.py leads guests here.
Python 3.6. Test: test_guest_chat.py
"""
import re
import secrets
import threading
import time

import agent_router
import conversation_store
import local_agent
import lookups
import planner
import robot_language
import training_sets
import weight_index

MOST_TEXT = 1000
KEEP_S, MOST_TALKS, MOST_LINES = 3600.0, 20, 8
NO_ORDERS = "You are here as a guest, so I don't do what I'm told, but I like to talk."
BUSY = "I am still thinking about another guest's question. Ask me again in a moment."
# Orders that others than robot_language.py understand, or that only the model would answer, as if he did it
ORDER = re.compile(r"^(?:(?:hey|ok|okay|please|now|twisty|just|can you|could you|will you|would you|i want you to)[, ]+)*"
                   r"(?:come (?:here|closer|over|to|with|back|on)|follow|go (?:to|away|home|there|over|in|out|up|down|on|after)|dance|drive|chase|approach|leave|stay|turn|look (?:around|left|right|up|down|behind)|stop|halt|wake up)\b|^go[.! ]*$", re.I)

_ONE, _LOCK, _TALKS = threading.Lock(), threading.Lock(), {}


def is_order(text):
    """Whether he would do something if somebody else wrote this."""
    return bool(ORDER.match(text) or robot_language.parse(text) or planner.destination(text) or local_agent.detect_direct_command(text)
                or text.startswith("/") or agent_router.explicit_external_provider(text) is not None)


def _talk(i):
    """(id, what was said in it before). An id that is not from here begins a new one: guests can't read other conversations."""
    now = time.monotonic()
    with _LOCK:
        for k in [k for k, t in _TALKS.items() if now - t["at"] > KEEP_S]:
            del _TALKS[k]
        if not isinstance(i, str) or i not in _TALKS:
            while len(_TALKS) >= MOST_TALKS:
                del _TALKS[min(_TALKS, key=lambda k: _TALKS[k]["at"])]
            i = "guest-" + secrets.token_urlsafe(16)
            _TALKS[i] = {"at": now, "lines": []}
        _TALKS[i]["at"] = now
        return i, list(_TALKS[i]["lines"])


def _keep(i, text, reply):
    with _LOCK:
        if i in _TALKS:
            _TALKS[i]["lines"] = (_TALKS[i]["lines"] + [{"role": "user", "text": text}, {"role": "assistant", "text": reply}])[-MOST_LINES:]


def answer(data, not_ready=lambda: None, before=lambda: None, view=lambda text: (None, None), near=lambda text: None, about_view=lambda text: False, doing=lambda text: None, himself=lambda text: None):
    """data: {"message", "conversation_id"}; nothing else in it counts. not_ready(): why he can't answer now, or None. before(): the model is
    about to be asked. view(text): (what the camera that it is about recognizes, its picture), or his whole answer in words. near(text): the answer if
    it asks what is around him, from his map. about_view(text): whether it is a question for a camera anyway. doing(text): the answer if
    it asks what he is doing."""
    text = str(data.get("message") or "").strip()[:MOST_TEXT]
    if not text:
        return {"reply": "", "error": "empty message"}
    i, before_this = _talk(data.get("conversation_id"))
    if is_order(text):
        return {"reply": NO_ORDERS, "conversation_id": i}
    does = doing(text) or himself(text) or training_sets.how_known(text, before_this[-1]["text"] if before_this else "")
    if does:
        _keep(i, text, does)
        return {"reply": does, "conversation_id": i}
    known = training_sets.known_index(text)[1]
    if known and training_sets.built_in(known):      # not what somebody taught him in a conversation of their own
        _keep(i, text, known)
        return {"reply": known, "conversation_id": i}
    around = near(text)
    if around:
        _keep(i, text, around)
        return {"reply": around, "conversation_id": i}
    if not _ONE.acquire(False):             # guests don't get to fill the queue of the model
        return {"reply": BUSY, "conversation_id": i}
    try:
        found = lookups.guest(text, facts=not agent_router.no_fact(text))       # without the model, so also while he drives
        if found:
            _keep(i, text, found)
            return {"reply": found, "conversation_id": i}
        why = not_ready()
        if why:
            return {"reply": why, "conversation_id": i}
        before()
        way = agent_router.keyword_route(text)
        index, see = way["index"], bool(way["use_vision"]) or about_view(text)
        if index == "general" and training_sets.about_question(text):
            index = training_sets.ABOUT
        if index == "vision_overlay" or see and not way["use_vision"]:       # nor do they draw on his picture
            index = "vision_scene"
        if weight_index.get_index(index) is None:
            index = "general"
        got = view(text) if see else (None, None)
        if isinstance(got, str):
            _keep(i, text, got)
            return {"reply": got, "conversation_id": i}
        seen, jpeg = got
        with agent_router.LLM_LOCK:
            reply, swap, _ = agent_router.execute(text, index, see, seen, before_this, image_jpeg=jpeg, examples=False)        # the examples are from other people's conversations
        if local_agent.parse_tool_calls(swap.get("raw_reply") or ""):       # he wants to look it up. Not for a guest
            reply = ""
    except Exception as e:
        print("[guest] no answer: %s" % str(e)[:200])
        return {"reply": "I can't answer that now. Try it again in a moment.", "conversation_id": i}
    finally:
        _ONE.release()
    reply = (reply or "").strip() or "I have no answer to that. Try asking me in another way."
    _keep(i, text, reply)
    return {"reply": reply + (conversation_store.GUESS if jpeg else conversation_store.UNCHECKED if index == "general" and lookups.is_fact(text) else ""), "conversation_id": i}
