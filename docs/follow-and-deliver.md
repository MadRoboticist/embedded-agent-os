# "Follow me" and "take this to (person)"

A plan. Step 1, the tracker, is built (`people_track.py`) and passes with made-up people. Dave tried it on him on December 30, 2026. Steps 2 and 3, driving after somebody (`follow.py`), are built and pass with made-up people; he has yet to try them for real. The rest isn't built. File names are in `jetson-native/`.

## What is there already

| Needed | There today |
|---|---|
| Understand the order | `robot_language.py`: fixed rules. The local model only turns odd wording into drive steps, and waits for "go" |
| See a person | `trt_detector.py`: "person" boxes. `seek.py` already looks and moves at the same time |
| Know who it is | `faces.py`: known faces, learned only from what a person said |
| Go to a place | `drive_to.py`, `planner.py`: a way around things on the map, checked again ten times a second |
| Know where he is | `scans.py`, `gyro.py`, `motion.py`, `awareness.py` |
| Carry | The basket in front. Each arm has one motor and no hand, so a person loads and unloads |
| Be stopped | "Twisty stop", E-stop, joystick, Xbox. Each steering command lives 0.4 to 2.5 s, then he stands |
| A list of places to drive to | `robolink.py`, `Mission`: one spot after another, given by the app |

## What stands in the way, as found in the code

1. **Nobody is tracked.** The detector says "a person", new in every picture. Nothing says that it is the same one as before.
2. **Names and places are not connected.** `faces.py` knows who, `awareness.py` knows where "a person" stood, and forgets it after 45 s (`MOVER_S`).
3. **Faces are off while he drives himself.** `_faces_wait()` pauses them during `drive_to`.
4. **A follower sees a back.** The camera pictures are 640 wide. With a view of about 60 degrees a face can be made out up to roughly 8 to 10 ft, and only from the front.
5. **People are obstacles.** `drive_to` keeps away from them, and `near.py` keeps what it saw standing somewhere for up to 5 minutes (`STANDS_S`) unless it sees the floor there again. Somebody who walks ahead could leave a trail that blocks him.
6. **He is slow.** By the speeds he is set up with (5.9 ft/s at setting 14, a fifth of that at setting 0), creep is about 0.4 ft/s. People walk at about 4. Setting 5 with a full stick is about 2.9 ft/s.
7. **The laser scanner sits low on the back.** His own body probably hides part of what is ahead. To be measured.
8. **Nothing sees a drop.** No sensor looks for stairs or edges.
9. **A task has no memory.** Orders are single moves. Nothing keeps "find Eric, then hand it over, then come back" and goes on after an interruption.

## Design

**Orders become one of a few fixed tasks**, each written and tested as a program: `follow`, `find person`, `come here`, `deliver`, `go back`. The words are matched by rules first. The local model may only choose one of these tasks and fill in the name, and then he repeats it and waits for "go". It never makes up a plan of its own. He doesn't call an API for this.

**Tracker (`people_track.py`, new).** One track for each person: place on the floor, speed, clothes (colors of the upper and lower half), name, and how sure.
- Every look is matched to the tracks by place, movement and clothes. The laser scanner adds an exact distance where it can see the legs.
- A name comes only from a known face, or from the person who said "follow me" and was in front of him alone. It stays with the track, not with the clothes for the next day.
- If two tracks could be the one, the answer is "not sure", never the likelier one.

**Follow (`follow.py`).** Built so, with one change: 3 ft is kept from people, 1.5 ft from things, or he would get around no corner in a hall.
- He keeps about 5 ft away unless he is told another distance ("follow me at 8 feet"), stops at 4 ft, and never backs up to keep the distance.
- He drives where the person walked, not straight at them: that floor was just walked on.
- The followed person is taken out of the obstacles for finding the way, but not for the stop: nothing, nobody, closer than 3 ft ahead.
- Around a corner the way that the person walked counts as the distance, so that he gets there before he loses sight of them.
- At setting 0 he makes about 1 ft/s at most. People have to walk slowly, and he asks them to wait.
- Not seen for 1 s: he stops. Then he turns once toward the side where they went. Still nothing: "I lost you", and he waits. He goes on only after a face he knows or "Twisty, follow me" again.
- Somebody steps between: he stops.
- Speed is raised in steps, each only after his stopping distance was measured at it.

**Last seen (`people_seen.json`, new).** When a known face is seen: who, which map, where, when. It stays on the robot, and is listed and deleted on the People tab. It also answers "where is Eric?"

**Deliver.** The steps, kept on the SSD so that he knows after a restart what he was doing. He doesn't drive on by himself then, he asks.
1. "Put it in my basket and say go."
2. Drive to where the person was last seen, or to the place that was named ("he is in the kitchen").
3. Turn once around slowly and look for the face. If not there, the next place, at most a few.
4. Come to about 4 ft and stop. "Eric, this is for you, from David."
5. Wait for "got it" (or a button on the page), then go back and report.
6. Not found: go back and say so.

He can't open doors, use stairs or tell whether the basket is loaded.

## Order of work

| Step | What | Moves him | Done when |
|---|---|---|---|
| 0 | Measure: time for one look, what the scanner sees ahead, stopping distance at settings 3 and 5 | with a person at the stop | numbers are in this file |
| 1 | Tracker, only shown on the page: name, distance, how sure. Built; the 20 tries with real people aren't counted yet | no | he stays with the right one of two people who cross, turn and leave the picture, in 20 of 20 tries |
| 2 | (built) "Follow me" in the simulator, with people who walk, cross, stop and vanish | no | no touch, never the wrong person |
| 3 | (to be tried) "Follow me" for real: at creep, then faster | yes | 10 rounds through the garage without help |
| 4 | Last seen, "where is Eric", "find Eric", "come here" | yes | finds a person in another part of the map |
| 5 | "Take this to Eric" | yes | 5 of 5 deliveries |
| 6 | Several tasks in a row, and other robots through Robolink | yes | |

What each step records (tracks that a person called right or wrong) can later teach a small net to tell people apart. Only what a person confirmed is used.
