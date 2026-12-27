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

`agent_server.py` starts `robot_service.py`, which keeps the USB heartbeat to the Mega running. The firmware is in `robot-base-controller`, and must be flashed first (`fw` 4).

- **E-STOP** is in the top bar of the web UI on every tab. It reports failure unless the Mega confirms it. It depends on Wi-Fi and the TX1, so keep a physical way to cut power.
- **Handing control to the agent:** press Share on the Xbox, or **Take control** in the Robot panel (Controls tab on a phone). The button works with or without an Xbox, but fails if the Xbox was used in the last 2 seconds.
- **Spoken commands need neither.** With no Xbox connected, a spoken drive or arm command takes control by itself, also right after power-on, unless someone is using the joystick (or did in the last 2 seconds) or the E-stop is latched. "Take control" does the same as the button, also with an idle Xbox connected; "release control" gives it up. The phrase can be changed under **Settings**, next to the wake word; "take control" itself always works. These work typed as well.
- **Clearing an E-stop by voice:** "Twisty, all clear", when no Xbox is connected. The sticks must be centered. "Twisty, take control" clears it as well and takes control in one go. Nothing moves until the next command, and a drive or arm command alone does not clear it. An E-stop set with Guide can be cleared this way (or with the button on the page) while the Xbox is off, from firmware 6 on; with an Xbox connected it takes Guide.
- **Help** in the top bar lists the commands. There you can also add your own: a phrase that stands for driving, arm and speed commands joined with "then". They work spoken and typed, follow the same limits, and are kept in `~/ssd-weights/commands.json`. A phrase can't replace a built-in command or contain a word for stopping.
- **What he knows about himself** is in `training_sets_data/about_twisty.json` and becomes the index `about_twisty`. A question that matches is answered from it without the model; a close one goes to the model with the closest pairs as examples. Rating an answer Bad retires it. Raise `VERSION` in `training_sets.py` after changing the file.
- **Camera training set** (Training tab): he keeps up to 30 pictures that differ from each other while you move him around, the big model chosen in the page describes them and checks each description against the picture again, and he trains on what passed. Every fifth picture is only for testing. The plain model, the old training and the new training answer questions about the test pictures, the big model scores them blind, and the best one stays. Pictures are in `~/ssd-weights/camera_set`.
- **Driving lessons** show him the views 1 second ago, half a second ago and now, and the move the person made next. One drive in four is kept for testing: he is asked for the move at moments he never trained on, and training that makes him worse is undone. Its drives then go back under New drives. **Results** on the Training tab says for every job that left the queue whether it was trained, kept for tests, thrown away or failed, and why. **Show what he would do** on the Controls tab puts his move next to yours while you drive. He never drives by himself from this. After an update that changes the trainer, rebuild it in Settings.
- **Drive labels:** on the Training tab, say what happened in a drive or at one moment of it. He learns it as the answer to "What is happening?". A drive marked "the wheels didn't move" teaches him no moves. If the camera view stays the same while the wheels are told to move, the Controls tab and the drive list say so.
- **Simulator:** the Sim tab drives a 3D model of him in a room, with the same commands. It can't reach the real robot. His measurements are estimates from a photo until you type the real ones. Code: `simulator.py`, test: `python3 jetson-native/test_simulator.py`.
- **His map** (Sim tab) is what he believes is around him, drawn in 3D. The detector fills it for free. *Look around* shows one camera picture to the API you choose, which names things and marks them; where they stand is computed here from the camera's height, tilt and angle, so type those under Simulator, His measurements. It is asked only when you press the button. Corrections (drag, tap, or say "the couch is 6 feet away", "that's not a table, it's a desk", "there is no chair") win over what he sees, teach him how far off the API's distances are, and tell him where he stands. Chat uses the map too, and the simulator can practice in it. It does not steer him yet. Kept in `awareness.json`. Code: `awareness.py`, test: `python3 jetson-native/test_awareness.py`.
- **Measuring his moves with the camera** (`eyes.py`): while the wheels turn, he follows small corners in the picture and works out from the floor how far he went and turned. It needs his camera height, tilt and view angle (Sim tab, Simulator) to be right. Without enough floor in view the wheels are used. Errors still add up: he does not recognize places yet.
- **What is close to him** (`near.py`): as he drives, the points followed in the pictures shift by an amount that tells how far away they are. Up to 4 m around him he keeps where the floor is clear (green on his map), what stands there (orange), and what he has not seen. No names or trained model are needed, so it also works outside. It is forgotten after 5 to 10 minutes. It informs his answers ("is it clear behind you?") and the chat model; it does not stop or steer him. Plain surfaces, glass and moving people can be missed.
- **Xbox controller:** the ESP32 is paired with one controller and connects to no other (Settings, Xbox controller). To pair a different one, hold View and Menu on the present one for 5 seconds, then hold the pair button on the new one. If the present one is lost, plug the ESP32 into the TX1, for example in place of the camera, and press *Pair a different controller*. It is flashed the same way: Check for updates, Xbox receiver firmware.
- **Tow post:** while it is on him (Sim, His measurements, or tell him "I took off your tow post"), his outline is longer by its reach. The planner, the simulator, what is close to him and the laser scanner all go by that outline.
- **Second camera:** the camera that the main view does not use runs beside it (Settings, Camera). *Look behind* on the video shows it. While "It looks backward" is ticked, it helps to measure his moves, fills in what is behind him, answers "what is behind you?", and *Look around* sends its picture too. Enter its height, tilt and angle under His measurements.
- **Laser scanner** (Slamtec RPLIDAR A2M8): switch it on under *His map*. Red posts show what it measures, about ten times a second. Set how it is turned and where it sits until the posts match the room. It does not stop or steer him yet. With more than one CP210x USB adapter, set `LIDAR_PORT`.
- **Finding his way** works in the simulator only: say "go to the couch" or tap the floor, in the made-up room or in the world on his map. An A* search over places and headings knows his length and width, so he goes through a door facing it, backs out where he can't turn, and says so when there is no way. It only knows what is on the map, so it doesn't move the real robot, and chat says so. Code: `planner.py`, test: `python3 jetson-native/test_planner.py`.
- **He never trains on his own guesses.** While no one uses him he guesses what he sees, searches the web for that name and trains on pictures whose own caption says it (Idle learning on the Training tab, `idle_learning.py`). The picture he guessed from is not saved or used. Training is kept only if he then answers more questions about held-out pictures correctly. This uses no big model and costs no tokens. What he trains on was said, rated or typed by a person, labelled by the big model you chose, or found on the web for a topic you asked for, with a caption that names it. The router trains on answers rated Good and on `training_sets_data/router.json`, not on its own past choices.
- **Idle time:** whatever you queued comes first, and interrupts training that he began by himself; that goes on afterwards. Only with nothing queued he learns by himself: practice, the router and web training take turns, also across restarts, and one that has nothing to do passes its turn on. Practice is what he was taught and, every other time, moments of trained drives that he has not learned from yet (one training takes up to 24). For an object he looks first at what the detector does not recognize, then at the rest of the view, then at pictures from recorded drives. If he already answers the test questions about it right, he skips the training. *Idle learning: Off* stops all of it.
- **Camera questions** get the live picture and the question, without old answers. Each answer's picture is kept (the last 200, in `~/ssd-weights/frames`), so Good and the fixes use the picture he answered about. Camera examples without a picture are not trained on.
- **Camera training before this version** cut each lesson to the length of its system prompt, which removed the question and most of the picture. Those adapters are renamed to `*.off` in `~/ssd-weights/loras` at the first start.
- **Wheelbase asleep:** left unused, the wheelbase may go idle, silent or answering without driving. With Mega firmware 12 it is then left alone and woken when someone drives or takes control; let the stick go once after that. *Wake wheelbase* on the Controls tab does it by hand. The wheelbase log shows both.
- **A page without contact** says so after 5 seconds and turns its drive buttons off. It loads itself again when the page on the robot is newer. In the background it gives its video connection back, because a browser allows only about six for all tabs.
- **Closing the page** or losing Wi-Fi changes nothing: he keeps control, finishes what he was told to do and goes on taking voice commands.
- **Taking it back:** move a stick, press Share, or press Release. An Xbox that connects or wakes up also takes control.
- **Losing the Xbox** while the agent is driving does not stop the base.
- **Arm motors:** hold the buttons in the Robot panel. They match the Xbox right stick: left/right is the left arm, up/down is the right arm. Arm power sets how hard they run, here and for chat commands. In chat, "raise" and "lower" mean what the arm does: the left arm goes up with stick left, the right arm with stick up. "Move your left arm left" or "right" follows the stick. They work without the wheelbase.
- **Agent speed:** the slider sets the wheelbase speed dial (0 to 14) used while the agent drives, like LB and RB on the Xbox.
- **Chat commands:** "drive forward", "turn left for 2 seconds", "back up slowly, then turn right", "move your wheels", "test your wheels", "raise your left arm", "lower both arms", "test your arms", "stop", "e-stop". These run at once, without the language model. A step lasts 1 second unless you say otherwise, at most 10, and a plan at most 30. "stop" ends a plan at any point.
- **Speed in chat:** add "slowly" (35%), "half speed", "full speed" or "at 40%" to a drive or arm command. For driving this sets the wheelbase speed dial for that step, whatever the Agent speed slider says. "Set your speed to 8", "faster" and "slower" move the slider itself. For arms it is motor power.
- **Other wording** ("scoot ahead a touch") goes to the local model. It shows how it read the request and waits for "go".
- **Not supported yet:** distances, angles, destinations and conditions ("if the path is clear"). It says so and does not move.
- **While the agent moves the robot by itself** (chat commands), the trainer saves its progress and exits, which frees its CPU and RAM, and the object detector and idle learning are paused. Training continues from its last finished step. This lasts until 15 seconds after its last movement, or as soon as a person takes over. The camera stream and llama-server keep running. Driving with the Xbox, the built-in joystick or the web controls does not affect training.
- **Interrupting the agent:** using any web drive or arm button, or Stop, while the agent is moving ends its plan and gives you control. It refuses motion commands until you press Resume, say "resume", or hand over again with **Take control** or Share. The old plan does not continue. Typing "stop" in chat only ends the plan.
- **Choosing the camera:** pick it under **Settings**. USB cameras can be plugged in while the agent runs. The choice is kept over restarts and in another USB port. If the chosen camera is missing he has no picture until it is back or you choose another; he does not switch by himself. The microphone is separate from this choice.

- **Recording your driving:** while a person drives with the Xbox, the built-in joystick or the web controls, camera frames and commands are saved 5 times a second under `~/ssd-weights/driving`. The agent's own motion is not recorded. Nothing is trained on by itself: open the **Training** page, tap a picture to play the drive, then **Queue for training** or **Delete**. Drives with less than 5 minutes between them are one package; *Show parts* opens the pieces. Each package is one low-priority `drive_learn` job on a separate `driving` index: camera view in, next move out. Taking it out of the queue puts it back with the new drives.
- **Training queue** (Training page): everything he will train on, in order: Fix model, Learn topics, camera photos, driving, idle learning. The arrows change the order and *Remove* takes a job out; the one that runs can only be canceled. The order survives a restart. Test: `python3 jetson-native/test_queue_order.py`.
- **Recordings on the disk:** When the recordings reach 4 GB (`ROBOT_RECORD_MAX_MB`), the oldest are deleted, trained ones first; queued ones are kept. The checkbox in the Robot panel turns recording off. Nothing uses the `driving` index to drive yet.
- Nothing checks for obstacles.

| Variable | Default | Meaning |
| --- | --- | --- |
| `ROBOT_BASE` | 1 | 0 disables the robot base |
| `ROBOT_PORT` | found automatically | needed if the Mega is a `ttyUSB` device |
| `ROBOT_MAX_SPEED` | 100 | percent used for a full-speed agent command |
| `ROBOT_TRAIN_HOLD` | 15 | seconds training stays on hold after the last movement |
| `ROBOT_RECORD` | 1 | 0 turns recording off |
| `ROBOT_RECORD_MAX_MB` | 4000 | size limit for recordings, oldest deleted first |
| `ROBOT_LESSONS` | 24 | camera frames used per training job |
| `ROBOT_DIAL` | 0 | agent speed dial at startup, at most 14 |

Starting the agent opens the port, which resets the Mega. Xbox control pauses for about 2 seconds.

Test without hardware: `python3 jetson-native/test_robot_service.py`

## Speech to text

Plug in a USB sound card or USB microphone and run `bash jetson-native/setup_speech.sh` once (without sudo). It works offline on the CPU. With no USB microphone it stays off and uses no memory; it can be plugged in or out at any time.

- Say the wake word: "Twisty, drive forward for two seconds". Or say "Twisty", then the rest within 8 seconds. The wake word can be changed on the Settings tab. When a sentence is ignored because he misheard his name, tap "I said Twisty" next to it: he remembers that mishearing and acts on the sentence.
- He acts on it right away, and what he heard appears in chat as your message. "Heard right" grades it. "Fix" corrects it afterwards, with the option to correct the same mishearing every time and to send it again. "Don't train on this" keeps the message, its reply and its ratings out of the training data. "Fix" and "Don't train on this" work on typed messages too.
- Excluding a message does not change weights that were already trained on it.
- The wake word may be anywhere in a sentence, and any word that sounds close to it counts ("whiskey" for Twisty, "rosy" for Rosie). This works for whatever wake word is set.
- **While he is thinking,** Cancel under a message drops it, and Edit also puts it back in the text box. Typing or saying "Twisty, never mind" or "Twisty, no, I meant turn left" does the same. This stops the model; a movement that already runs is ended with "stop".
- "Check before sending" makes what he heard wait in the text box until you press Send.
- "Twisty, stop" stops him whoever is driving, and acts before you finish the sentence. If the joystick or the Xbox is moving him, it latches the E-stop, because nothing else ends their commands. The Stop button does the same. "stop" without the wake word does nothing. "Emergency stop" always works, without the wake word. Neither goes through chat.
- Commands follow the same rules as typed ones. Audio is never saved. Sentences meant for him are logged with corrections and grades in `~/ssd-weights/speech_log.jsonl`.
- `AGENT_MIC=plughw:2,0` picks a device, `AGENT_SPEECH=0` turns speech off.

Check the sound card, microphone and recognition with `python3 jetson-native/check_speech.py` (stop the agent first; nothing moves). `--play` plays your voice back, `--volume 80` sets the microphone volume, and the agent uses it from then on.

A noisy robot can drown out your voice. Do not rely on speech as the only way to stop it.

## Starting and stopping

`bash jetson-native/run.sh` starts the agent in the background and returns when it is ready. It keeps running when you close the SSH session, and does not need an open web page. `run.sh stop`, `run.sh status` and `run.sh log` do what they say; the output is in `~/ssd-weights/agent.log`. `run.sh --foreground` runs it in the terminal instead.

`run.sh autostart on` makes it start when the TX1 powers on, `autostart off` undoes that; both are also in the update panel under **Advanced**. An update brings the service up to date by itself. It also gives that user access to the Mega, microphone and camera, and hands back files that an earlier start with `sudo` left to root. It then starts as the same user and with the same settings, after the SSD is mounted. It does not take control of the base by itself: that still takes **Take control**, a spoken command or Share.

A blue dot on the Settings tab means there is a software update. He looks on GitHub when he starts, whenever somebody opens the page or comes back to it, and every half hour, and installs nothing by himself.

**APIs:** he never asks one by himself. `api_use.py` is the only door: a request leaves only inside `api_use.asked("what for")`, which only code behind a button marked API (or a typed `/api`, `/grok` ...) may open, and every request is written to `$AGENT_WEIGHTS_ROOT/api_use.json`, shown under Settings, Models. Test: `python3 jetson-native/test_api_use.py`, which also fails if a new place opens the door. An API is asked to teach him, not only to answer: a chat answer becomes an `api_answer` lesson of its index (used as an example at once, trained on later, dropped when rated Bad), Fix output and Fix model are lessons already, and Auto-fill becomes one when you press Save & Train. Failed or cut off answers, and questions that only make sense in the conversation, are not kept.

**Practicing what he was taught (`practice.py`):** every answer rated Good, corrected by you, fixed or given by an API, and every review label is a lesson on the SSD. In idle time he practices the lessons of one skill at a time: he measures which ones he knows, trains on up to 8 that he doesn't, and measures again. If he got worse at lessons that were not in that round, the new weights are thrown away. A lesson ends when he knows it, or when more rounds stop helping. The Training tab shows how far he is under *What you taught him*, with the answers rated Bad that still need a right one. **Fix model** is asked right when you press it and saved before any training, so a restart loses nothing. The same API is not asked again about the same answer until its lessons are used up. Test: `test_practice.py`.

**Knowing things again (`sight.py`):** Look around sends the pictures of both cameras in one short request and gets bare rows back. For each thing named with a sureness of 60 % or more he keeps small details of how it looks (ORB points, no pictures) and looks for them himself every few seconds while he stands. A match puts the thing, and him, in the right place on the map without an API. It needs something with a pattern or edges; plain surfaces give too little, and then he claims nothing. The same pictures, with what is in them, are lessons for the camera index. Test: `test_sight.py`.

**People:** he recognizes faces that somebody has given a name. When he sees somebody he doesn't know, he asks for the name in the chat, with the picture he took: put it in the box under the picture, or say `Twisty, my name is ...`. The **People** tab lists the faces that still need a name (a blue dot says there are some) and everybody he knows, with every picture he learned from. There, people and photos can be added and removed; if a photo shows several people, he asks which one is meant. *Skip* means he won't ask about that face again until he restarts. While he trains he looks for faces about every 6 to 10 seconds instead of every second or two. He only learns from what a person said or added, never from his own guesses. Below a clear match he says that he isn't sure. Everything is worked out and kept on the TX1, in `$AGENT_WEIGHTS_ROOT/faces`: at most 16 faces without a name, for up to 30 days, and the names he recognizes are not sent to the APIs (a name in the conversation goes along if you press Ask). The recognition model (37 MB, from OpenCV's model zoo) is fetched once by itself. Like the rest of the page, the pictures can be seen by anybody on the same network.

**Which version he runs:** he follows the `main` branch. Under **Settings**, *Version of his software* switches him to another branch on GitHub to try something out, and back to `main`. If that version does not load, or stops within a minute, he goes back to the one before. When only the web page differs, updates and switches happen without a restart. *Version of the robot base* does the same for the robot base repo, on its own. That never restarts him, and the Mega and the ESP32 keep the firmware they have until you flash them.

**Restart robot** restarts his software and the Mega, the TX1 stays on. **Restart TX1** and **Shut down TX1** are at the bottom of the Settings page. Restart stops the agent cleanly, restarts the TX1, and the page comes back by itself when he runs again. Shut down stops the agent and switches the TX1 off cleanly. Use it before cutting the power. When he starts by himself at power on, the service does this and no password is needed; otherwise it takes `sudo` without a password.

He also keeps control of the base when the page is closed, until **Release**, the Xbox or the joystick takes it back.

**Time spent learning (`study_log.py`):** the pie and bars on the Training tab: how long the trainer computed, by category, subject and topic, shared out evenly over the lessons of each training. Pale bars are trainings that were thrown away. Kept in `training/study.jsonl`; the first time it takes over what the list of results still knows.

**Is he getting better? (`exam.py`):** a fixed exam in five parts that he never trains on: web pictures and drives that were held out, and `training_sets_data/exam.json`. It runs while he is idle when his training has changed, at most once a day, or with *Test him now*, and never asks an API. His answers are compared question by question with those of the untrained model and of his first exam. It says better or worse only if that would happen by chance less than once in 20 times.

**Better, worse, or can't tell (`judge.py`):** after driving lessons and web training he takes a test on drives and pictures he never trained on, before the new weights are used. The trainer says how likely he finds each possible answer, not only whether he was right. Every right answer counts the same however common it is, so always giving the same answer is worth no more than guessing blind. New weights are refused as harmful only if chance is an unlikely reason. If the tests can't tell, the weights that did better are used and the lessons stay. Weights that would drive on more often where a person stopped or backed up are never used. Old driving weights that do clearly worse than none are dropped, and after every 24 new lessons weights trained from nothing compete with the ones he has.

**First learn, then judge:** a skill gets a number of hours to learn (Training, His skills; 10, and 1 for choosing the right skill) before any of its training can be thrown out. Until then he takes the tests and shows the results, but keeps and builds on everything, unless the numbers in the weights broke. Only training that is in his weights counts.

**Reflexes (`reactions.py`):** a tiny model that learns from every moment of the trained drives in seconds and answers in milliseconds, where the big one needs an hour for a few dozen moments. It takes the same tests, and is used only if it passes them. It keeps quiet in views unlike anything it has learned and when the camera is dark. A label like "bumped into the door" at a moment of a drive makes him stop there. All of this only makes suggestions while a person drives. It never moves him.

**Every skill an expert (`experts.py`):** one lesson in eight is set aside and never trained on, except what a person or an API taught him. During training the trainer looks at those after every pass, keeps the last weights that are not worse on them, stops when they got worse twice (overfitting) and stops when there is nothing left to learn. A training that did harm is refused, and the next one of that skill takes half the steps. If that does harm too, the skill gets twice the room (rank, up to 32) without changing what it knows, or, if there is nothing it doesn't know, a rest until it has 8 new lessons. The router is graded question by question, learns only from what it gets wrong, is graded again, and is not trained at all while everything is right.

**Less computing for the same result:** his adapters sit in the top 8 of 32 layers, so what the lower 24 make of a lesson never changes. The trainer remembers it in `training/frozen` (up to 3 GB, `AGENT_TRAIN_CACHE_DISK_MB`), so only the first pass of a lesson ever computes them. The weights come out byte for byte the same.

**Better training methods (`methods.py`):** once a day while he is idle, or with *Compare now*, he learns the same lessons from nothing in up to three ways with the same computing, and each is measured on lessons that were set aside. What wins clearly over at least 3 trials is used for his real training, then changes of that are tried. Compared are the size of the corrections, the lessons per correction and how often he goes through the lessons, for words and for pictures apart. The exam doesn't choose, it only undoes a change after which he does worse. *Download all results* gives one JSON file with everything, for working on the methods by hand.

**Memory of the TX1 (`memory_use.py`):** Settings, *Memory of the TX1*, *Look* lists what runs, what he needs and what he doesn't, such as the desktop. What you tick is switched off when the TX1 restarts, by the step of his service that runs as root at power on, and comes back when you untick it. Only programs on a fixed list can be switched off. The desktop stays if the Wi-Fi password belongs to its user, and comes back by itself if he has no network 4 minutes later.

## Updates from the web UI

**Check for updates** on the Settings page shows what is new on GitHub for the current branch. **Update and restart** stops the agent, pulls, runs the setup scripts you ticked and starts it again, with progress in the browser. A version that does not load, or stops with an error in its first minute, is replaced by the previous one. Files you changed on the robot are never overwritten. When only the web page, the robot base files, tests or documentation changed, the button says **Update without a restart**: the agent keeps running and the page reloads.

The same button also pulls `robot-base-controller`, expected next to this repo (or set `ROBOT_BASE_REPO`). Tick **Mega firmware** to compile it and flash the Mega; it is ticked already when the board has an older version, and otherwise under **Advanced** with the setup scripts. If compiling fails, the board keeps what it has. This needs `arduino-cli`, and the wheelbase may have to be unplugged and plugged back in afterwards.

Start the agent with `run.sh` for this to work. Git must be able to pull without asking for a login. The scripts can only run from here if `sudo` works without a password; the page shows the command to run in a terminal otherwise. Anyone who can open the web UI can press these buttons, but only the fixed list in `update.py` can run.

## Internal disk full

`sudo python3 jetson-native/move_to_ssd.py` shows which big folders can move to the SSD, `--go` copies them, switches over and checks every link, but deletes nothing. `--check` tests the folders, links and copies again at any time. After a reboot, `--finish` checks again and deletes the originals; it refuses if any link is broken. `--undo` puts the originals back. Every path stays the same, so links and scripts keep working. Stop the agent and `cd ~` first: folders in use are skipped.
