# Twisty: the agent on the Jetson TX1

The software that runs on the robot: his web page on port 8888, local models, voice, map, driving and learning. It talks over USB to the Arduino Mega in [robot-base-controller](https://github.com/MadRoboticist/robot-base-controller), and can be reached from outside through the tele-op app Robolink (`robolink-control`).

It is a different program from the older command-line agent in `/opt/agent-os`, see [README-agent-os.md](README-agent-os.md).

**Contents:** [Install](#install) · [Start, stop, update](#start-stop-update) · [His page](#his-page) · [Control and stopping](#control-and-stopping) · [Driving](#driving) · [Commands](#commands) · [Cameras and sensors](#cameras-and-sensors) · [How he knows where he is](#how-he-knows-where-he-is) · [His map](#his-map) · [Going to a place](#going-to-a-place) · [Simulator](#simulator) · [Hearing](#hearing) · [Voice and music](#voice-and-music) · [People](#people) · [Learning](#learning) · [Learning to drive](#learning-to-drive) · [APIs](#apis) · [Robolink, Wi-Fi, sharing maps](#robolink-wi-fi-sharing-maps) · [When something goes wrong](#when-something-goes-wrong) · [Settings by environment variable](#settings-by-environment-variable) · [For developers](#for-developers)

**What it is not:** a safety system. The E-stop on the page needs Wi-Fi and the TX1, a spoken stop needs a microphone that hears you, and his sensors can miss things. Keep a physical way to cut power.

## Install

For a Jetson TX1 with JetPack 4.x: Ubuntu 18.04, Python 3.6, OpenCV 4.1.1, CUDA 10.2, TensorRT 8.2. An SSD is expected; models, maps and recordings are kept in `~/ssd-weights`. Put `robot-base-controller` next to this repository, the update button looks for it there.

```bash
git clone https://github.com/MadRoboticist/embedded-agent-os.git
```

Then, from inside the repository, once each:

| Script | What for |
| --- | --- |
| `jetson-native/setup_vlm.sh` | builds llama.cpp b5488 for the TX1 and fetches the local model, SmolVLM-500M (Q8_0) with its picture part. An hour or more |
| `jetson-native/setup_fast_weights.sh` | teaches llama-server to load and drop weight sets while it runs, so that new weights need no restart. Compiles one file in the folder of the step before; `--undo` goes back |
| `jetson-native/setup_lora_trainer.sh` | builds the trainer, `tx1-lora-train`, and `tx1-img-embed`, which needs the llama.cpp of the step before |
| `jetson-native/setup_detector.sh` | builds the object detector, YOLOv5n with TensorRT |
| `jetson-native/setup_speech.sh` | speech to text with Vosk. Without sudo |

Without SmolVLM he falls back to Qwen2.5-0.5B (`setup_local_llm.sh`), which sees no pictures. `setup_ssd_swap.sh` makes an 8 GB swap file on the SSD; `run.sh` runs it by itself when there is none.

The base must be flashed first. He needs Mega firmware 4 or newer; waking the wheelbase needs 12, the motion sensor 13, the setting for how hard the Xbox stick lowers the arms 14, and Take control with an Xbox stick that rests off center 15, and the version of the ESP32's firmware under Settings, Software 16.

## Start, stop, update

`bash jetson-native/run.sh` starts him in the background. He keeps running when the terminal or the page is closed.

| Command | |
| --- | --- |
| `run.sh stop`, `status`, `log` | stop, is he running and where, follow what he prints (`~/ssd-weights/agent.log`) |
| `run.sh autostart on` / `off` | start when the TX1 powers on, as the service `twisty-agent.service`, and again 20 seconds after a crash |
| `run.sh --foreground` | run in this terminal |

A second service, `twisty-door.service`, keeps the way in through Robolink open while the first one restarts. The autostart service also gives his user access to the Mega, microphone and camera, hands back files that belong to root, waits for the SSD, and lets **Restart TX1** and **Shut down TX1** work without a password. It keeps the environment variables listed [below](#settings-by-environment-variable) that were set when it was made. Starting does not take control of the base.

First in **Settings**: **Sleep**, **Restart robot** (his software and the Mega, the TX1 stays on), **Restart TX1**, **Shut down TX1**. Shut down before you cut the power. **Exit** in the top bar ends the agent.

### Updates

He looks on GitHub when he starts, when somebody opens the page or comes back to it, and every half hour. A blue dot on **Settings** means there is something new; he installs nothing by himself. Under **Settings, Software**:

- **Check for updates** shows what is new. **Update and restart** stops him, pulls, runs the setup scripts you ticked and starts him again, with the progress on the page. If only the page, tests, documentation or files of the robot base changed, it is **Update without a restart**.
- A version that can't be loaded, or stops with an error in its first minute, is replaced by the one before. Files you changed on the robot are never overwritten.
- **Version of his software** and **Version of the robot base** choose the branch of each repository, `main` or another one to try something. The boards keep their firmware until you flash them.
- **Finished branches on GitHub** are listed after *Check for updates* when all their work is in `main`. *Delete* asks first, and nothing is deleted by itself. The branch he is on is not listed, nor one that unfinished work builds on. Only on the network at home, not through Robolink. This uses the SSH key on the TX1, also when only the address of `robot-base-controller` goes by SSH. The key must be allowed to push.
- **Mega firmware** and **Xbox receiver firmware** (while the ESP32 is plugged into the TX1; the laser scanner can stay plugged in) are compiled and flashed from there, with `arduino-cli`. If compiling fails, the board keeps what it has. Afterwards the wheelbase may have to be unplugged and plugged back in.
- Setup scripts that need `sudo` only run from there if it asks for no password; else the page shows the command. Only the fixed list `SCRIPTS` in `update.py` can run.

Anybody on the same network can open the page and press its buttons.

## His page

`http://<name>.local:8888` or his address. Tabs: **Chat**, **Map**, **Training**, **People**, **Music**, **Settings**. The top bar is there on every tab: **E-STOP**, **Take control** (which reads **Release** while he has control), **Sim**, **Help** (what he can be told), full screen (the button with four corners), **Exit**.

- **The picture** shows one of his cameras, **Front**, **Floor** or **Back**, or **Map**. The arrows in its corner make it fill the page.
- **Drive** in the picture opens the controls over it, from any tab, in full screen: stick, speed, arms, **Stop**, **Clear E-stop**, **Resume**, **Reconnect**. Held sideways, the stick is left and the arms are right of the picture. *Hide controls*, turning the phone or leaving full screen lets go of the stick. The phone's Back closes it.
- **Full screen** by the button at the top holds for the whole app until you press it again. The browser shows a notice when full screen begins, which no page can prevent.
- **Second picture:** beside the Front or Back camera, on the Map tab and in full screen: what that camera should see by his map (*+ Expected*), *+ Floor camera*, *+ Map*, or *One picture*. Held sideways also *Map in the corner*.
- **+ Cam** appears when a camera is plugged in that does nothing yet.
- Closing the page or losing Wi-Fi: he keeps control, finishes what he was told and listens to voice commands. A page without contact says so and turns its drive buttons off. In the background it gives its video connection back.

## Control and stopping

Who moves the base is decided in the Mega: built-in joystick first, then the Xbox, then the TX1.

- **Giving him control:** **Take control**, "Twisty, take control", or Share on the Xbox. It fails if the Xbox or the joystick was used in the last 2 seconds, and says which control is in the way. From Mega firmware 15 on only a change counts as use, or a stick held far over; before, a worn stick that rests off center or a stuck button kept him out for good. With no Xbox connected, a spoken drive or arm command takes control by itself. The control phrase can be changed under Settings, Voice; "take control" always works.
- **Taking it back:** move a stick or press any button on the Xbox (before firmware 15 only the sticks, Share and Guide), press Share or **Release**, or say "release control". An Xbox that connects or wakes up takes control, too. Losing the Xbox while he drives does not stop the base.
- **Interrupting:** any drive or arm button on the page, or **Stop**, ends his plan. He refuses to move until **Resume**, "resume", or control is handed over again. The old plan does not go on.

**Stopping by voice: only "Twisty stop" and "emergency stop".**

| | |
| --- | --- |
| "Twisty, stop" | "stop" right after his name. Works before the sentence is over, whoever drives. If the joystick or the Xbox moves him, it latches the E-stop, because nothing else ends their commands. **Stop** on the page does the same |
| "emergency stop" | latches the E-stop. Needs no name. Works in chat mode, asleep and while he speaks |
| typed "stop ..." | whatever is typed counts as said to him. A message that begins with "stop" stops him first, then he does the rest: "stop, turn left" |
| **E-STOP** | reports failure unless the Mega confirms it |

**Clearing an E-stop:** **Clear E-stop** under Drive, or "Twisty, all clear" or "take control" while no Xbox is connected. The sticks must be centered. Guide on the Xbox latches one and clears any. One that Guide set needs Guide again while an Xbox is connected. "Emergency stop" never clears it, nor does a drive command.

**Wheelbase asleep:** left unused it may go idle. With Mega firmware 12 it is left alone then, and woken when somebody drives or takes control; let the stick go once after that. *Wake wheelbase* is under Settings, Driving and arms, *Wheelbase doesn't respond?*, with the wheelbase log.

**Xbox controller:** the ESP32 is paired with one controller and connects to no other. To pair another, hold View and Menu on the present one for 5 seconds, then the pair button on the new one. If the present one is lost, plug the ESP32 into the TX1 and press *Pair a different controller* (Settings, Xbox controller).

## Driving

**When a person drives, the stick goes to the wheels as it is.** No speed control and no correction lies in between, whether it comes from the page, the Xbox or the joystick.

**The page's direct line** (`stick_line.py`): while the drive controls are open, what a person holds goes over a line of its own (a WebSocket), not over the connections that the video, the map and the states share. When those were busy for half a second he used to stop. Without a line the commands go as requests, as before. He still stops within half a second when the page falls silent, and at once when the line breaks. The wheelbase log says which way a push came that ended too early. The finger may slide off the stick, to any place on the screen: he goes on until it is lifted. If Android takes the touch for a swipe of its own he stops, and the page and the wheelbase log say so.

- **Two things decide the speed**, as on the wheelbase: how far the stick is pushed, and the speed setting (0 to 14). 0 is his slowest, not standing still.
- *Stick 0–100%*, *0–50%* or *0–25%* on the page is what the wheels get with the stick all the way out. Each phone or computer remembers its own.
- **Arms** (`arms.json`): *Arms up* and *Arms down* under Settings, Driving and arms, say how hard they run, 50% and 30% at first. Down is lower because the weight helps. They hold for the buttons, chat and Robolink, and down also for the Xbox stick (firmware 14, which keeps it without the TX1). On the Xbox right stick, left and right is the left arm (left is up), up and down the right arm. They work without the wheelbase.

**Creep** (`creep.py`) is what he uses for commands without a speed, "slowly", "until you see ..." and going to a place; **ultra creep** for "very slowly" and once around. Both run at speed setting 0. Until something else is found or set, ultra creep is 25% stick and creep 35%. Under Settings, *Driving and arms*, *Creep speeds* there are six fields to set by hand (forward, backward and turning), which count more than what he finds, and *Let him find them*: as long as the picture stands still for 2 seconds he pushes the stick a little more, without letting go, because at a stop his brake closes. That gives ultra creep. Then he goes on pushing, to find how fast he may turn with his pictures still clear: creep.

**Pulling to one side** (`steering.py`): the stick is compared with how he really moves. When he drives himself he steers against it, by 30% of the stick at most.

**What he does by himself when told to move:** a plain command ("drive forward") checks no obstacles. "Until you see ..." and going to a place do.

## Commands

The **?** beside the chat box, or **Help** at the top, lists every hardwired command by category. The list is `HELP` in `robot_language.py`, and `test_commands.py` checks that each phrase does what it says. They run at once, without the language model, spoken or typed.

- A step lasts 1 second unless you say otherwise, at most 10; a plan at most 30. Steps are joined with "then".
- "At 40%", "half speed" is the stick. "At speed 3" is the setting, for that step. "Set your speed to 8", "faster", "slower" change the setting itself. For arms a percentage is motor power.
- **Until he sees something** (`seek.py`): "turn right until you see a motorcycle", "look for a dog". The detector decides, so it must be one of its 80 kinds or one you taught it. He looks again while standing before he believes it, and gives up after one full turn or 45 seconds of turning, after 20 seconds of driving, or where something is in the way.
- **Other wording** goes to the local model, which may only answer with phrases that he knows. He says how he understood it and waits for "go", 30 seconds.
- **What a message means** (`meaning.py`): when he couldn't do what he was told, the next message may ask for it again in any words. The model guesses, he asks, and what a person confirmed is kept in `meanings.json`.
- **Looking things up** (`lookups.py`): the time and date, sums and timers on the robot; the weather from [Open-Meteo](https://open-meteo.com/en/terms) (free, no key, not for commercial use) facts from Wikipedia, and how wide, tall, long or heavy something is from Wikidata. Guests may ask for all of that except timers and the weather at home, which would tell them the town. If nothing is found and the language model answers a question about the world, he says that it isn't checked. The answer is said as it was found, without the language model, and is never a lesson. A question with "you", "my", "this" or the name of somebody he knows is not sent, and neither is one that is clearly for his camera ("what color is the door", "what is on the table") or a request to draw. Start with "look up" to send it anyway. The town and a switch for the internet part are under Settings, *Looking things up*. If nothing fits, the local model answers as before.
- **Not supported:** distances, angles and conditions other than seeing something. He says so and does not move.
- **Your own commands:** at the end of the list. A phrase that stands for driving, arm and speed commands. It can't replace a built-in one or contain a word for stopping. Kept in `commands.json`.
- While he is thinking, *Cancel* and *Edit* under a message, "never mind" or "no, I meant turn left" take it back.
- "Restart", "reboot" and "shut down" wait 6 seconds for a "cancel".

**"Follow me"** (`people_track.py`) is begun: he keeps hold of one person and shows under the picture who it is, how far away and how sure he is. He doesn't drive after anybody yet. Each picture of the camera that looks ahead is matched to the people he saw before by place, movement and the colors of their clothes. The distance comes from the depth camera, else the laser scanner, else the picture. One person whose face he knows is taken at once; otherwise he asks in the chat with a photo of everybody he sees. If two could be the one he says that he isn't sure and asks again, and after 8 seconds out of sight only a known face or your "yes" counts. Photos and clothes stay in memory until he stops; no API is asked. The object detector stays on meanwhile and training waits. It needs up to a minute to start, and ends when nobody has asked it for 90 seconds.

The rest of it, and bringing things to somebody, is still a plan: [docs/follow-and-deliver.md](../docs/follow-and-deliver.md).

## Cameras and sensors

Settings, **Cameras and sensors**. USB devices go by what they are (maker, model, serial number), not by their port.

| | |
| --- | --- |
| **Front** | looks ahead. An Intel RealSense D435: color, and how far away everything is |
| **Floor** | looks at the floor before him, so that he runs into nothing. A Logitech C270 |
| **Back** | the camera on the TX1's own board (OV5693) |
| Laser scanner | Slamtec RPLIDAR A2M8, about 10 turns a second, on the rear cover |
| Motion sensor | GY-521 (MPU-6050) on pins 20 and 21 of the Mega |
| Sound | a USB speakerphone or speaker, and any USB microphone |

In the code the floor camera is the main one, `front`; the one that looks ahead is `up`, the *Second front camera*; the one behind is `back`. With only one camera in front, that one is called Front. Any of them may be missing.

- **Place them on him** (`sensors.py`) shows him from the side, above and behind. Drag each camera, the scanner or the speakerphone to where it sits and its ring to where it points, or type inches and degrees. If two cameras are mixed up, choose the other one under *Which camera it is*. Nothing changes until you save. When a camera itself was moved, start a new map.
- **How wide a camera sees** is taken from what is known of it unless typed or measured from his photos: a RealSense is asked for its factory calibration, the C270 is taken as 42.8°, the board's camera as 68.4°.
- **RealSense** (`depth.py`): 0.25 to 4 m, about five times a second, through the camera driver of Linux, without Intel's library. From the floor he works out how high it sits and how it is tilted, and uses no distances until then. A USB 3 port gives a finer picture.
- **Floor camera** (`floor_cam.py`): tells floor from things in each single picture, up to five times a second, also while nothing can tell how he moves. The lower edge of its picture is taken for the front of his basket. It learned that from 76 photos of one garage: leaves, stains, cracks and mats are floor; boxes, pallets, wheels, tools, hoses and chains are things. In parts of the garage that were kept out of its learning it found the thing in his lane in all 34 photos that had one, and took bare floor for a thing in 7 of 36, mostly at hard edges between sunlight and shadow. On another kind of floor he may stop for nothing. Only for a camera that points down by 25° or more. The judging runs in a program of its own (`apart.py`): beside the other threads of the server one look took 1.7 s and more instead of a few ms, so his pictures of the floor were up to 7 s old and he held himself back. The log says for each second of a drive how old the picture is and how long a look takes.
- **Laser scanner** (`lidar.py`): a point counts only if the turn before hit the same spot. With several USB adapters of its kind set `LIDAR_PORT`. If it sits tipped it sees the floor on one side as a line that goes along with him; he finds the angle while he turns (`scans.Floor`) and leaves the floor out, or you type it. What turns along with him, like a trailer, is left out.
- **Motion sensor** (`gyro.py`): how he turns, also in the dark. After a start he must stand still for a few seconds. It can't tell how far he went, but it feels whether the wheels roll.
- **Tow post:** tick it, or say "your tow post is on", and he keeps room for it.

## How he knows where he is

He has no sensors on the wheels.

- **Together** (`fusion.py`): an extended Kalman filter over what the wheels are told, the laser scanner, the depth camera, the floor and back camera and the motion sensor. Each counts by how exact it is, late pictures go in at the moment they were taken, and it finds out how strong his wheels really are. It places him on the map and never changes what the wheels are told.
- **They watch each other** (`awareness.by_all`): whoever says that he stands while he is told to drive must have shown before that it sees him move. A scanner that follows the floor, or a floor camera on bare concrete, is left out for a while.
- **Each by itself:** `scans.py` lays one turn of the scanner over another, `deep_ride.py` does so with pictures of distances, `eyes.py` follows points in the camera pictures, `gyro.py` feels the turn, `motion.py` learns what the stick does at each speed setting and how long the brake takes to open.
- **On the map** (`stitch.py`, `awareness.py`): landmarks and scans of kept photos put him right. If what the cameras see fits somewhere else on the map, he puts himself there; two photos must agree, from different cameras or places. If he doesn't know where he is he adds nothing. After a start at an unknown place the page asks whether it is the same spot, another one, or a new map.
- **By hand:** tap his name on the map, *Move him by hand*, drag and turn, *Put him here*. Dragging alone does nothing.

After each drive the log has a line beginning with "a drive:", with what each sensor measured. *How exact it is* on the Map tab has the last drive and who counts at the moment.

## His map

The **Map** tab. Only a person begins, opens, joins and deletes maps. When a place looks like one on another map, he asks. Everything about a map is saved, so a restart works nothing out twice.

**Making one:** *New map*, then **Take photos all around**, or "Twisty, look around" (`around.py`). He needs control and room to turn. He turns once around in ultra creep without stopping, takes pictures with every camera, and puts the sharpest in every 8 degrees on the map. He ends when he sees again what he saw at first, when something is too close, or when he can't tell for 25 seconds whether he turns. Do it at a few places and drive him from one to the next: while anybody drives him with *Mapping* on, he keeps photos, too.

**What it shows** (*What the map shows*):

| | |
| --- | --- |
| Photos in 3D | each photo with its shape (`relief.py`), from the depth camera, landmarks and the floor; a small network, MiDaS, fills in the rest. Where his laser map (`walls.py`) has a wall, it stands there, straight, with the photos on it; gray where only the laser has seen it. For looking at |
| Green tiles | floor that his cameras see as free, right around him (`near.py`, up to 4 m, forgotten after some minutes) |
| Orange cubes | what was measured to stand there, anywhere on the map, in squares of 10 cm (`solid.py`). This is what he drives around |
| Red cubes | what the laser scanner hits now; darker ones were hit from at least three places (`votes.py`) and are only for looking at |
| Boxes | things with a name |
| *All cubes* | turns the three kinds of cubes on or off together |

Drag to look around, pinch to zoom, and push the map aside with two fingers or the right mouse button. *Follow* or *Above* brings it back to the middle. *Follow*, *Above* and *Cameras* are above it, *Cameras* being what each one should see by the map.

**Putting photos together:**

- By himself while he moves and stands (`stitch.py`, `spots.py`, `level.py`): photos that show the same are linked, all links are fitted with the least contradiction, full turns teach him how the cameras sit. Photos whose place isn't known are kept but not drawn.
- **Put the photos together** (`rebuild.py`): works out from up to 240 photos alone where each was taken and how the lenses see, with COLMAP. Fetched once, 310 MB, into `~/ssd-weights/rebuild_engine`. No API.
- **Ask ... to re-stitch** (`restitch.py`): an API says which of up to 24 photos show the same spots. He measures each himself and uses only what holds.
- *Put it back as it was* undoes both of them.

**Things on the map** (`awareness.py`): the detector adds them for free. *Ask ... to look around* shows an API the camera pictures of this moment, *Name everything on this map (API)* the photos of the whole map, 24 in a request, each only once (`name_map.py`). An API gives names only; where a thing stands is measured. Things named once are known again by their details (`sight.py`). What you say counts more than what he sees: "the couch is 6 feet away", "that's not a table, it's a desk", "there is no chair".

*Save the photos of this map as a file* gives a zip with the photos, for working on the stitching. It shows whoever is on them.

The file in which robots exchange maps (`.rmap`) is described at the top of `maps.py`.

## Going to a place

Tap the floor on his map, or a thing and *Go there*, or say "go to the couch". He shows the way and drives it when you press **Go** or say "go" (`drive_to.py`). After a start he first has to recognize something on his map. Until then he drives only to spots within 10 feet of him, by what the laser scanner and the cameras see around him. He slows down for what his floor camera sees standing on the floor ahead, stops about a foot before it reaches his basket or takes another way, and doesn't go forward without a fresh picture of the floor. It can miss something, so stay close to the E-stop. His wheelchair base brakes whenever he stands, and opens the brake only while the stick is held for about 2 seconds without a gap ([BRAKE.md](BRAKE.md)). So he begins with little stick and winds up slowly, for 3 to 5 seconds, until his sensors see him roll. If nothing moves him in 20 seconds he stops and says how hard he pushed. He steers ten times a second, whatever his cameras are busy with. Low things that the laser scanner has hit are remembered when he comes too close to see them. Each try, and why it ended, is in his log.

- **The way** (`planner.py`): an A* search over places and headings that knows how long and wide he is. He keeps 2 inches free on each side. In the simulator he drives through a 36 inch opening; through one of 34 or less a way exists only when everything was measured well, and he mostly refuses it. What stands somewhere counts only as large as it was measured (`solid.spots`, `Near.spots`), not as the whole cube that the map shows.
- **On the way** he looks ten times a second whether any part of him, also his tail in a turn, would come too close to what is on the map, close to him, or seen by the laser. He goes slowly where nobody has seen the floor, looks for another way when something is in it, and gives up after a few.
- **Speed** (`pid.py`): keeps him at the speed that was asked for, going and turning apart. A PI control, slow on purpose, so that he doesn't overshoot although his eyes are late. Only here, never when a person drives.
- He stops by himself when nothing measures how he moves, when he gets nowhere, or when he doesn't know where he is.
- He can miss glass, plain walls, what is lower or higher than his sensors look, and people who step in front of him. No sensor looks for stairs or edges. Stay near.

## Simulator

**Sim** in the top bar, address `/sim/`: his normal page for a made-up Twisty in a made-up room or in one of his maps. `sim_mode.py` starts his own software a second time, and `virtual.py` gives it made-up cameras, laser scanner, motion sensor, wheelbase and detector. One person can drive the real robot while another uses the simulator: which one a command is for is in its address, and it never falls through to the real one. It has maps and chats of its own (`~/ssd-weights/sim`), trains nothing and asks no API. *The simulated world* on the Map tab chooses where he is and shows how far off he believes to be. It ends ten minutes after the last use.

## Hearing

Offline, with Vosk (`speech.py`). Without a USB microphone it is off.

- "Twisty, drive forward", or "Twisty", then the rest within 8 seconds. His name may be anywhere in the sentence, and words that sound like it count. He answers a greeting that ends with it, too: "Hi Twisty", "Good morning, Twisty". "Hey Twisty" only calls him, and he waits for the rest. The wake word is under Settings, Voice.
- **Better hearing** (`hearing.py`, `hear.c`), *Get it* under Settings, Voice: a better model writes down each finished sentence, Vosk then only listens for his name, commands and stops. 325 MB to download, 100 MB stay.
- **Listens with** chooses the microphone. If the chosen one is unplugged he uses another until it is back.
- **Chat mode:** "Twisty, chat mode". He answers without his name in front, until "chat mode off", 5 quiet minutes, sleep or a restart. Driving, control, switching off and learning still need his name. Training stands back meanwhile.
- What he heard appears in the chat. *Heard right*, *Fix* and *Don't train on this* are under it. When he misheard his name, tap "I said Twisty". *Check before sending* lets it wait in the text box.
- **Sound of his brakes** (`brake_sound.py`), under Settings, Driving and arms: *Record* keeps what every microphone hears together with the stick and the motion sensor, for at most 3 minutes, to learn about its clicks. He also hears them himself (`brake_ear.py`): *Brake on* or *Brake off* is on the camera picture and the map, and the log says at which stick it opened. Nothing that drives him uses that yet, see [BRAKE.md](BRAKE.md).
- **Sleep** (`rest.py`): "Twisty, go to sleep". Cameras off, detector and nets out of memory, control given up; he trains and listens for "Twisty, wake up". Driving him or writing to him wakes him, too.
- **Asked too early** (`not_yet.py`): while his language model, hearing or software loads he says what is missing and to try again in a minute, from recordings of his own voice, as his voice isn't loaded then either. He makes them once, after his first words in a voice and manner. Without his hearing he can't tell who was meant, so he answers any talk nearby, at most every 15 seconds and three times. Typed questions stay in the chat with that answer; so do spoken ones, once he can write them down and if he finds his name in them. He never carries them out late. The same goes for a question he finds no answer to.
- **How fast he answers:** greetings, other small talk and questions about himself are answered at once, without the model, the cameras or the object detector, and his answers to greetings are recorded in his voice ahead of time. Other answers don't wait for the detector to start either; only "what do you see" does. Where the seconds went is in `agent.log`, in the lines that begin with `[speech]`, `[voice]` and `[detector]`.
- When neither his name nor an order that moves, restarts or switches him off was heard clearly, he asks first: *Did you say "reboot"? Say "go" or "cancel".* A stop is never asked about.
- **What he heard** (`voice_log.py`), under Settings, Voice: each sentence with the time, what he took it for, and what he answered or why he ignored it. Also when he stopped or went quiet because he thought that he heard it. If he had spoken just before, it says how many seconds before, because then it may have been his own voice. The newest 500 for him and the newest 200 others, in `voice_log.jsonl`. *Download* gives it as text, *Clear* deletes it. The others can be people who talk to each other, or a TV. While he sleeps nothing is kept.
- **His speaker:** only one program can have it. PulseAudio, the sound program of Ubuntu, takes it even when the desktop is off. He asks it to leave USB sound cards alone, ends it if it doesn't let go, and unmutes the speaker. In Ubuntu's sound settings a card can be given back to it. The log says who had the speaker.
- **Listening in** (`listen_in.py`): the speaker sign at the bottom left of the picture, or *Hear what he hears* under Settings, Voice, plays live what his microphone picks up, on a phone or a PC, about half a second late, more through Robolink. At home and through Robolink ("Its own page"). *Listen* under Settings, Voice has to be on. In the same room use headphones, or it can howl. At home whoever can open his page can listen, as with his cameras.
- Audio is never saved to a disk. Corrections and grades of sentences for him are in `speech_log.jsonl`, which *Clear* leaves alone.

`python3 jetson-native/check_speech.py` checks microphone and recognition; stop the agent first.

## Voice and music

**Voice** (`voice.py`, `melody.py`): offline with Piper. *Get this voice* under Settings, Voice, about 100 MB. Six voices of British men, manner calm, upbeat or happy, and pitch, rise and fall, pace.

- He says answers to what was spoken, and what he tells by himself. Answers to typed messages only when switched on. Long answers are cut; the rest is in the chat. He greets when he has woken up, or has started and can hear.
- While he speaks only "emergency stop", "Twisty stop" and his name count, and each silences him. He never says a sentence that would work as one of the stops.
- After he asked for a name, an answer counts for 10 seconds without the wake word.
- Voices: Northern from [OpenSLR 83](http://www.openslr.org/83/), Southern, Midlands and Surrey from [VCTK](https://datashare.ed.ac.uk/handle/10283/3443), Alan from Mycroft, which is for private use only.

**Music** (`music.py`), the Music tab: upload songs, add a link that leads straight to the sound, queue, playlists, and one intro song ("Twisty, play your intro song"). **Find music** (`music_find.py`) looks for free music without an account or key: internet radio (radio-browser.info), songs on Audius, and concerts and old recordings of the Internet Archive. Play it, queue it, or keep it: a whole recording becomes a playlist. In words: "play some jazz", "play *song*", "play the playlist *name*", "next song", "pause the music" or "music off", "turn the music up". Those leave what he is doing alone. Spoken, "stop" right after his name always stops all of him, so "Twisty, stop the music" does too; typed, it only ends the music. He looks among his own first. A station or song from the internet is tried before he says that he plays it: if it doesn't answer, he takes the next one, then the other sources. The first song fetches ffmpeg, 25 MB. It pauses when he speaks or hears his name, a stop ends it, and it is quieter while he drives by himself. YouTube, Spotify and the like don't let other programs play their music, so their links are refused. `python3 test_music_find.py real` asks the real services.

## People

The **People** tab (`faces.py`, `face_net.py`). He recognizes faces that somebody has given a name, with all his cameras, and learns only from what a person said or added. When he sees somebody new he asks in the chat, with the picture; answer there, or say "Twisty, my name is ...". A blue dot on the tab says that faces wait for a name: at most 16, up to 30 days. While he drives by himself he looks for none. Everything stays on the TX1, in `~/ssd-weights/faces`; the recognition model (37 MB) is fetched once.

## Learning

**He never trains on his own guesses.** What he trains on was said, rated or typed by a person, given by an API you asked, or found on the web with a caption that names it. The router (which chooses the index for a message) learns from what a person taught it, answers rated Good, `training_sets_data/router.json` and the everyday questions of `routing_check.json`.

**Weight indices** (`weight_index.py`, `experts.py`): small sets of trained weights (LoRA) beside the local model, one for each skill. The Training tab lists them with weights, lessons, hours and tests.

- *Add an index*: name, what it is for, things you would say, and whether he has to look at something. *Add a lesson*: a question and its right answer, with a picture if it needs one. Until there are weights he goes by the lessons as examples.
- *Reset* sets the weights aside, he learns again from the same lessons. *Delete* takes the lessons as well, and the index itself unless the software needs it. Files stay on the SSD, renamed to end in `.off`.
- **In memory** (`lora_cache.py`): the router, the two indices he uses most, and the ones used last, 10 in all (`AGENT_LORA_SETS`). One that is missing is loaded when a question needs it, and the one unused for longest makes room. New weights are loaded while he goes on. This needs `setup_fast_weights.sh`; without it llama-server loads every set at the start and restarts for new weights.
- **Who answers:** a drawing request, a question about the picture and a sentence you gave an index go by fixed rules. For the rest the trained router chooses, once it got at least 3 in 4 right on questions it never trained on, and no fewer than the word rules where those are not certain; until then word rules do, which look at how a question is built (`question_kind.py`) and then at its words. The trained router is asked only where the rules are not certain, because asking costs two switches. A switch itself is a number that goes along with the question; what takes time is that the model reads the instructions of the other index anew. `training_sets_data/routing_check.json` has questions in everyday wordings that `test_routing.py` sends through the rules. No index is made from a message. Topics he made that way earlier get no messages unless they have weights or 3 lessons; the Training tab lists the others with a button to delete them.
- Once an hour, while idle, similar indices that he made by himself are merged, and those unused for 14 days with next to nothing in them are put away (`AGENT_INDEX_PRUNE_DAYS`).
- One lesson in eight is never trained on, except what a person or an API taught him. The trainer stops when those get worse. A training that did harm is refused, and the next one is gentler or gets more room.
- **First learn, then judge:** 100 hours (adjustable) before any training can be thrown out. The router gets none: one that chooses worse is never kept. Driving is kept until he has once done better than guessing.

**The queue** comes first, in the order you give it: corrections, topics, camera pictures, drives. It survives a restart. Every list on the tab has a button that clears it.

**When training waits.** He always goes on after the last finished step, also after a restart.

- *Pause all training* holds everything until *Resume training*: what runs, the queue and what he does with nothing queued. It survives a restart and leaves the *Idle learning* switch as it is.
- While you use him (messages, commands, music, driving from the page, the Xbox or the joystick, "follow me") and until 90 seconds after (`TRAIN_AFTER_USE`). *Go on now* ends that wait. So do *Fix* and *Learn*, which ask for training.
- While he moves by himself, and in chat mode.
- Driving with the Xbox or the joystick stops it too, since the log of 2027-01-01: training ran during an Xbox drive and the TX1 answered late. It goes on 90 seconds after the last push, as after driving from the page. The object detector and the cameras go on meanwhile. The recording of the drive comes first as well: the trainer gets only what is left of the processor, and waits if fewer than 3.75 new pictures a second are recorded.

**With nothing queued** the router comes first and then every other time, as long as it has something to learn, because every question depends on it. In between the others take turns, also across restarts. *Idle learning: Off* on the Training tab stops all of them, and the exam.

- **Practice** (`practice.py`): what he was taught, until he knows it; every other time, moments of trained drives he has not learned from yet.
- **The router**: 96 of its lessons at a time, those he hasn't looked at first, with some of every skill among them. It learns from what it gets wrong, and only the name of the right skill. New weights are kept only if they choose at least as well as the old ones on 24 questions it never trains on.
- **The trainer** (`lora/tx1_lora_train.cpp`) works out once what several lessons begin with, such as the list of skills, and remembers what the layers below the trained ones make of each lesson.
- **The web** (`idle_learning.py`, `web_trainer.py`): he guesses what he sees, looks that name up at Wikipedia, Wikimedia and DuckDuckGo, and trains on pictures whose own caption says it. His own picture is not sent or used. Kept only if he does better on pictures that were held out.
- **Train on your PCs** (`pc_train.py`, `pc/`): Windows PCs of his owner train his skills while they are on, with an NVIDIA card or on the processor. On the PC, open his page, Training, *Train on your PCs*, *Add a PC*, and open the downloaded file. It installs Python and PyTorch into one folder (about 3 GB to download with an NVIDIA card, else 200 MB), needs no administrator rights, and runs in the background from then on. To remove it: Start menu, *Remove Twisty trainer*. The PC asks him, at home only, and everything is signed with a key made for that PC. With several PCs each trains another skill, and the one with the card gets the first in the line, the router. They use half of the processor, or the card with 0.7 GB left free, and only half of the time while another program uses it, so that a game goes on. When the NVIDIA card gets warm (78 °C) they rest longer, at 85 °C they take a break until it is at 78 °C. His driving and lessons with pictures are trained there, too: the photos go over the home network, and the PC turns them into rows for his model and sends those back, so that he doesn't have to. The lessons for the test stay with him. How far a training is goes to him every two minutes: after a restart, a pause, sleep or on battery it goes on where it was, and another PC can take over. *Pause* and *Continue* are on his page and in Robolink. He uses new weights only if he is better with them, and a new router only if the test questions end up at the right skill more often than now. While a PC is there, and a day after (changeable), he trains nothing by himself. Drives that are queued wait for the PC in the same way, unless it could not do them. Robolink shows all of it to its owner, not to guests.
- **Better ways to train** (`methods.py`), once a day: the same lessons learned in up to three ways. A clear winner after at least 3 trials is used from then on, and undone if the exam gets worse.

**Good and Bad:** Good makes a lesson of an answer, Bad takes it out. Under a bad one: type the right answer, *Correct this answer (API)* for one right answer, or *Make a training set (API)* for several lessons to train on next. The right answer takes the place of the wrong one in the chat, also for the model, with what he said first below it. The lesson goes to the skill that answers that question now. An answer that was skipped, or deleted with its topic, stays under *Answers you rated Bad*, *Skipped or deleted*, until it is brought back or deleted for good. *Train now* under a corrected answer, or one rated Good, trains on it before everything else that waits, *Queue for training* after it (`practice.py`). What runs is finished first, and he doesn't train while he drives. The chat then says whether the new weights were kept. He reads only the last two exchanges of a chat, without failed answers and those rated Bad. *Topic* beside the right answer says where it goes; the one that fits is picked already, and the question goes there from then on. *Delete this topic* under a message that he once made a topic of moves your ratings and right answers to where they belong.

**Pictures from his camera** (`camera_set.py`): up to 30 pictures while you move him around; the API you chose describes them and checks each description, and every fifth is only for testing. *Photos to review* are things he wasn't sure about; what you say teaches the detector, too (`custom_classes.py`).

**Measuring it:** `judge.py` compares before and after on questions he never trained on, by how likely he finds each answer, and says better or worse only if chance is an unlikely reason. **Is he getting better?** (`exam.py`) is a fixed exam in five parts, while he is idle, at most every 20 hours, or with *Test him now*. **Time spent learning** (`study_log.py`) shows the hours by category, subject and topic; pale bars were thrown away.

**The trainer** (`lora/tx1_lora_train.cpp`, `lora_trainer.py`) runs on the CPU, trains the top 8 layers, and remembers what the lower ones make of each lesson in `training/frozen` (up to 3 GB). After an update that changes it, tick *Trainer (rebuild)*.

What he knows about himself is `training_sets_data/about_twisty.json`; raise `VERSION` in `training_sets.py` after changing it. Both his ready answers and the lessons of the index `about_twisty` come from it, and an answer that is taken out leaves his lessons. A question about one of his parts in other words gets the closest fact, not an answer of the small model. Small talk (greetings, goodbyes, thanks, jokes, passing remarks) is `small_talk.json`, with `SMALL_VERSION`: he answers the usual ones at once, for others the closest ones are his examples, and a correction counts at once.

## Learning to drive

**Recording** (`drive_recorder.py`): while a person drives, five times a second: the pictures of all cameras, what the laser scanner and the depth camera measure in 36 directions, how fast he turns, whether he rolls, where he is, and the stick. His own motion is not recorded. Kept in `~/ssd-weights/driving`, up to 12 GB, then the oldest go, trained ones first. *Record my driving* is under Settings, Driving and arms.

**Full recordings** (`bag.py`): whenever his wheels or arms move, whoever steers, every reading and every command to the Mega goes into one recording, each with the time when it was measured or sent, on one clock. Training reads a drive through it: picture, stick, place and distances of a lesson are from the same moment (`drive_recorder.synced`). `python3 bag.py <folder>` says what is in one and lets the laser scanner and the motion sensor find his way anew from it. Up to 4 GB, then the oldest go. The page lists them under *Full recordings*, and makes a small copy there, in `.zip` parts of 8 MB for sending from a phone. `bag.Bag` reads those, too, once they are unpacked into one folder.

**New drives** on the Training tab: tap a picture to play one, then *Queue for training* or *Delete*. Nothing is trained on before that. Drives with less than 5 minutes between them are one package. You can say what happened in a drive or at a moment of it. One drive in four is kept for testing.

**Shortest drive to keep**, in the same place: the time in which he is told to move, added up over a whole drive with all its parts. If it is less than that, the drive is not kept and not trained on; if it is enough, every part stays, however short. 3 seconds at first, 0 keeps every drive. Time in which he stands doesn't count; the 2 seconds in which his brake opens do. Only 5 minutes after the last part is a drive over and judged. Shorter ones that were saved before stay until you press *Delete them*. When you change the time, what leaves the queue because of it comes back when you change it again. A drive with a label stays and is trained on however short it is, and the parts that test him stay. The recordings of `bag.py` and his map have nothing to do with it.

Two models learn the same question: from here, with what every sensor says, he has to be *there* in 3 seconds, so how is the stick pushed? *There* is where he really was 3 seconds later, as his sensors measured it.

- **The big one**, the index `driving` of the local model: which of eight ways the stick is pushed, and how far.
- **The small one, his reflexes** (`goals.py`): the stick itself, in milliseconds. It learns while nobody drives. Each sensor is taken away now and then, so that he copes when one fails. It also practices in made-up rooms (`sim_drives.py`); real drives decide whether that helps, and only they are the test.

**He does not drive by either of them yet.** *Show what he would do* (Settings, Driving and arms) shows their answers while you drive. **How well he drives** has the tests, and *Reset driving*: weights and lessons are set aside and all drives are new again.

## APIs

He never asks one by himself. A request leaves only inside `api_use.asked("what for")`, which only code behind a button marked API, or a typed `/api`, `/grok`, `/claude`, `/openai`, `/gemini`, `/openrouter` or `/base44` may open. Every request is written to `api_use.json` before it goes, and is listed under Settings, *AI and API keys*, where the keys are, too. `test_api_use.py` fails if a new place opens that door.

An answer teaches him: it becomes a lesson of its index, is used as an example at once and trained on later. The same thing is not asked twice.

## Robolink, Wi-Fi, sharing maps

**Robolink** (`robolink.py`): Settings, Robolink: the address of the app, his name, his password. From then on he connects whenever he starts. The first person who opens him there with the password owns him. Video, driving, his position and his whole page go through a Cloudflare quick tunnel that he opens outward, and only a pass signed by the app gets in. The tunnel and the sign-ins belong to a small program of their own, `robolink_door.py`, so an update or *Restart robot* does not disconnect anybody and needs no new address from Cloudflare: the open page waits and comes back, as at home. While he is away it says that nothing there can stop him. With autostart on it also stays through a crash. *Exit* and *Restart TX1* close it, and after those the address is a new one. Without the tunnel commands still come through the app, but no video. The same rules hold as on his page, and he stops 0.6 seconds after the last sign that a button is held. In a mission he takes the spots that the app gives him and drives there; without the app he stops after 15 seconds. If Cloudflare refuses an address (error 429), he waits 5 to 30 minutes.

**Guests**: Settings, Robolink, *Guest password*, next to his own. It is set only there: he tells it to the app, which checks it when somebody opens him. *Remove guest password* ends it, and whoever is connected is out within 15 minutes. Who opens him with it sees all his cameras, his map in 3D with him on it, and how he is, and can chat with him. The map is only to look at. For people who watch it nothing is worked out: they get the floor, the shapes and the cubes as they were last made, so many of them are little work for him. The model of him in it is his own, too: `robot_model.py` builds it in his measured sizes as a standard 3D file (glTF, `.glb`). A robot that looks different gets its own by putting a `model.glb` into the folder of the weights (`~/ssd-weights`), at most 20 MB. Nothing else: no driving, arms, E-STOP, taking control, missions, or his own page. Writing "stop" to him does nothing either. The door enforces that with a list of what is allowed (`robolink_door.py`), so anything new is closed to guests until it is added there. They may ask him what he sees (front camera, or the back or floor one if they ask about that) and what is near him. He answers that from what his detector recognizes and from his map, and says so if he gets no picture or is not sure. Only a question about something in the picture, such as its color, goes to the language model, and he calls that answer a guess. He answers you the same way in your own chat, where he also says who is there; what you taught him about a question still comes first. While he drives himself he asks them to wait, because the language model plans his driving, too; what he is doing he tells them even then. He doesn't say who the people are that he recognizes. Questions about himself (his computer, his arms, his sensors, where he thinks) are answered from `training_sets_data/about_twisty.json`, for guests and for you, and never from a picture; what you taught him comes first for you. He tells a guest no password, address or network, and not whose robot he is. Their chat is a way of its own (`guest_chat.py`) that leads only to the language model and never to anything that carries out an order. It is not kept, learned from or said aloud. Nor does the model see examples from other conversations when it answers a guest. This is about Robolink: his page on port 8888 has no password, so whoever is on the network at home can use all of it.

**Wi-Fi** (`wifi.py`): Settings, Wi-Fi: add, change, forget or connect networks. Saved keys are never shown. If a change fails he goes back to the network before. The card also says how to reach him by name, `http://<name>.local:8888` and `ssh <user>@<name>.local`. That is his name under Robolink, and follows it at the next *Restart TX1*.

**Sharing maps** (`map_share.py`): off until switched on under Settings, Robolink. Landmarks, points, names of things and the floor from above go to the app and to your other robots; photos stay on him. *Ask the app's AI where he is* sends one photo, each time you press it.

## When something goes wrong

Settings, *When something goes wrong*:

- **The last note** (`alive.py`): once a minute he writes down Wi-Fi, address, Robolink, camera, load and memory. After a hard switch-off the page shows the last one. *Download his log* gives that, the end of `agent.log`, and `performance.log`: once a minute how much each of his threads and programs worked, their memory, and whether the wheels got their commands in time (`performance.py`). It can hold what was said to him.
- **Memory and drives** (`memory_use.py`, `drives.py`): how full the drives are, what runs, and what he doesn't need, such as the desktop. What you tick is off from the next restart of the TX1. The desktop comes back by itself if he has no network then.
- **Terminal** (`terminal.py`): a command line like SSH, with the TX1's own password. Not through Robolink, closed for ten minutes after five wrong passwords. Text only, no `nano` or `top`. **Copy all** copies its text and nothing else of the page. **Clear** empties it, and what runs goes on.

**Internal disk full:** `sudo python3 jetson-native/move_to_ssd.py` shows which big folders can move to the SSD, `--go` copies them and switches over but deletes nothing, `--check` tests all links again, `--finish` (after a restart) deletes the originals and refuses if a link is broken, `--undo` puts them back. Paths stay the same. Stop the agent first.

## Settings by environment variable

| Variable | Default | |
| --- | --- | --- |
| `AGENT_WEIGHTS_ROOT` * | `~/ssd-weights` | his data folder |
| `AGENT_PORT` * | 8888 | port of his page |
| `ROBOT_BASE` | 1 | 0: no robot base |
| `ROBOT_PORT` * | found | needed if the Mega is a `ttyUSB` device |
| `ROBOT_BASE_REPO` * | next to this one | where robot-base-controller is |
| `ROBOT_MAX_SPEED` * | 100 | percent of the stick for a full-speed command |
| `ROBOT_DIAL` * | 0 | speed setting at the start, at most 14 |
| `ROBOT_TRAIN_HOLD` | 15 | seconds that training waits after his last movement |
| `ROBOT_RECORD` * | 1 | 0: no recording of drives |
| `ROBOT_RECORD_MAX_MB` | 12000 | room for recordings |
| `ROBOT_BAG` | 1 | 0: no full recordings, see `bag.py` |
| `ROBOT_BAG_MAX_MB` | 4000 | room for full recordings |
| `ROBOT_LESSONS` | 24 | moments of drives in one training |
| `LIDAR_PORT` * | found | port of the laser scanner |
| `AGENT_SPEECH` | 1 | 0: no speech to text |
| `AGENT_MIC`, `AGENT_SPEAKER` | found | an ALSA device such as `plughw:2,0` |
| `AGENT_TRAIN_CACHE_DISK_MB` | 3000 | what the trainer may remember on the SSD |
| `AGENT_LORA_LAYERS` | 8 | how many of the top layers are trained |
| `LLAMA_CTX` | 4096 | context of the local model |
| `LLAMA_SERVER` * | `/usr/local/bin/llama-server` | |

Those with * are kept by `run.sh autostart on`.

## For developers

**Rules that the code relies on**

- Python 3.6 and OpenCV 4.1.1, numpy, no scipy. 4 GB of memory for everything.
- `web_ui.html` is the whole page, one file, plain ES5, read from disk for every visit.
- Opening the Mega's port resets it. `robot_service.py` owns it, through `robot_base.py`.
- An update restarts him unless only `web_ui.html`, `*.md` or `test_*.py` changed (`update.page_only`).
- He follows the branch chosen in Settings. New work goes to a test branch, is tried on him, and is merged into `main` then.

**Where things are**

| | |
| --- | --- |
| Server and page | `agent_server.py`, `web_ui.html`, `stick_line.py`, `robolink.py`, `robolink_door.py`, `guest_chat.py`, `robot_model.py`, `sim_mode.py`, `update.py`, `run.sh`, `start_agent.sh` |
| Language | `robot_language.py` (commands), `agent_router.py` (index and answer), `question_kind.py`, `local_agent.py`, `meaning.py`, `lookups.py`, `conversation_store.py`, `chat_turns.py`, `api_use.py` |
| Base | `external/overlay/opt/agent/hardware/robot_base.py` (the USB packets), `robot_service.py`, `motion_priority.py`, `steering.py`, `creep.py`, `pid.py`, `xbox_link.py`, `usb_ports.py` |
| Cameras | `vision_detector.py` (streams), `trt_detector.py` (objects), `scene_graph.py`, `depth.py`, `floor_cam.py`, `sensors.py`, `simulator.py` (his measurements) |
| Position | `fusion.py`, `awareness.py`, `scans.py`, `lidar.py`, `deep_ride.py`, `eyes.py`, `gyro.py`, `motion.py` |
| Map | `walls.py` (the laser map, and his place on it), `along.py` (how far he goes, by the laser), `stitch.py`, `spots.py`, `level.py`, `relief.py`, `near.py`, `solid.py`, `votes.py`, `maps.py`, `map_share.py`, `rebuild.py`, `restitch.py`, `name_map.py`, `sight.py` |
| Moving by himself | `planner.py`, `drive_to.py`, `seek.py`, `around.py`, `people_track.py` (whom he follows) |
| Sound | `speech.py`, `not_yet.py`, `voice_log.py`, `wake_word.py`, `hearing.py`, `listen_in.py`, `voice.py`, `melody.py`, `music.py`, `music_find.py`, `rest.py` |
| Learning | `lora_trainer.py`, `weight_index.py`, `experts.py`, `pc_train.py`, `judge.py`, `practice.py`, `exam.py`, `methods.py`, `idle_learning.py`, `web_trainer.py`, `camera_set.py`, `review_queue.py`, `custom_classes.py`, `study_log.py`, `training_sets.py` |
| Learning to drive | `drive_recorder.py`, `bag.py`, `goals.py`, `reactions.py`, `sim_drives.py` |

Each of them says at its top what it does. `agent_gui*.py`, `camera_gui*.py`, `camera_chat*.py`, `agent_core.py`, `robot_chat.py`, `light_detect.py`, `local_vision.py`, `real_local_detect.py`, `ask_grok_adapter.py` and the `*deepstream*` files are earlier experiments that nothing here uses.

**When something was measured.** Every picture, turn of the laser scanner, picture of distances and line of the motion sensor has the time when it was taken, all on `time.monotonic()`. A USB camera's driver tells it, and where none does it is guessed (`vision_detector.LATE_S`). `frame()` and `fresh_frame()` give a `Shot`: still `(number, picture)`, with `.at` when it was taken and `.off` how far off that may be. `VisionSystem.pair()` gives the pictures of two cameras from the same moment, for the page that shows both. In the log of a drive, `ages` says how old each reading was. Test: `test_time_stamps.py`.

**Data folder** (`~/ssd-weights`): `index.json`, `datasets/`, `loras/` and `training/` (what he learned), `maps/` and the map in use beside it (`awareness.json`, `stitch/`, `relief/`, `sight.json`), `driving/`, `faces/`, `conversations/`, `frames/` (pictures of the last 200 answers), `models/`, `music/`, and one small `.json` for most settings. API keys are in `~/.config/agent`.

**Tests** need no robot, except `test_camera.py`, which looks whether the camera on the board works. Each is a program of its own:

```bash
cd jetson-native && python3 test_commands.py
```

`test_mobile_layout.py`, `test_web_ui_reload.py` and `test_commands.py` cover most changes of the page and the commands.

These fail on a PC, most of them the same way with the code before this version:

- `test_api_providers.py` needs the trainer installed, `test_lora_training.py` needs the model file of a TX1 set up for it.
- `test_camera_answers.py`, `test_review_queue.py`, `test_trainer_stop.py`: one or a few checks each, not looked into.
- `test_spots.py tie`: places are tied together about 15 cm off, more than the test allows.
- `test_update.py` needs `robot-base-controller` next to this repository.
