# His brake

Twisty stands on a wheelchair base. It has a failsafe brake that closes whenever he stands.

- From a stop the stick must be held until the brake is open and the motors turn. Until he moves that takes about 2 seconds, less with
  more stick, and very long close to the least that moves him. The brake itself is open much sooner, see below.
- It must be held **without a gap**. If the stick goes back to rest before he rolls, the brake closes again and the wait begins anew.
  Whoever pushes for a second, looks, and pushes again never moves him.
- Once he rolls he answers fast. Shortly after he stands the brake is closed again.

What this means for a program that drives him:

- Steer in a loop that waits for nothing, and send the next command before the last one runs out. A command still has to run out, so that
  he stops when the program hangs.
- Begin low and wind up slowly (`pid.py`), so that he starts to roll slower than he is meant to. Nobody sees at once that he rolls.
- Don't call him stuck in the first seconds, and don't let a command alone move him on his map (`Awareness._believed`).
- Don't let the stick go to rest between two moves that belong together.

The made-up wheelbases have this brake, too: `simulator.opens_s()`.

## What it sounds like

It clicks once when it opens and once when it closes, loud and clear on both of his microphones. From one recording by Dave (`brake_sound.py`,
December 31, 2026, 55 seconds, stick of the page, speed 0, 15 pushes and 30 clicks):

- **It opens fast**, at most about 0.25 s after the stick leaves the dead band, also when the stick is only just outside of it.
- **Then he still stands.** At half of the stick he began to move about 0.6 s after the click forward, and to turn after about 0.3 s, both slowly at
  first. So the brake is only a small part of the 2 seconds above. The rest comes after it has opened.
- **Just outside of the dead band the brake opens and he doesn't move**, as far as the motion sensor can tell, in the 1 second that it was tried.
- **It closes** within about 0.2 s when he stands, and after about 0.6 s when he has to roll out first.
- **Dead band:** it opened at 10 to 11% forward and closed again at about 9 to 10%. Sideways it stayed shut at 7% and opened at 11%. Backward
  and other speed settings are not measured.

The stick is known only 5 times a second from the page, so the times are good to about 0.2 s.

`brake_ear.py` hears the clicks live, with the microphone that he listens with anyway: 30 of 30 in that recording, on either microphone, and nothing else.
Where he can't rely on that he knows it: while he plays music or talks, while the room is loud, and when a click should have come and didn't. Then he
goes by movement and the stick: open if he moves or is driven, else most likely closed. With drums, house music and talk mixed into that recording he
was sure and wrong for at most 2% of the time.
The page shows it on the camera picture and the map (Brake on, Brake off), and he writes each opening to the log (`[brake] open at stick ...`). Nothing that drives him uses it yet.

## What the wheelbase says

Whether the wheelbase tells when the brake opens isn't known yet. Its answers are in his log once a second while he drives by himself
(`[drive_to] ... says ...`), and after each start in one line for the recorded drives of people, by rest, the first 2 seconds of a push, and later.
