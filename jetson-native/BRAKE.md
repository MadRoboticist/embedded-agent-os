# His brake

Twisty stands on a wheelchair base. It has a failsafe brake that closes whenever he stands.

- From a stop the stick must be held until the brake is open. Only then do the motors turn. That takes about 2 seconds, less with
  more stick, and very long close to the least that moves him.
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

Dave hears it click open soon after the stick leaves the dead band, and closed at once when it is let go from slow driving; quick taps click it on and
off. So the brake itself may be much faster than the 2 seconds above, and the rest of that wait something else. Not measured yet. Whether he can hear that is being looked into: `brake_sound.py` records all microphones
together with the stick.

Whether the wheelbase tells when the brake opens isn't known yet. Its answers are in his log once a second while he drives by himself
(`[drive_to] ... says ...`), and after each start in one line for the recorded drives of people, by rest, the first 2 seconds of a push, and later.
