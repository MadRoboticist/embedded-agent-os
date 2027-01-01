#!/usr/bin/env python3
"""What a sentence asks about, by how it is built rather than by single words: "who invented the wheel" is no driving and "how old are you" is
about him. The word rules of agent_router.py ask this first. Takes no time and no model. Python 3.6 compatible."""
import re

import training_sets

HIMSELF, DRIVING, KNOWLEDGE, VIEW, DRAW = "himself", "driving", "knowledge", "view", "draw"

_START = r"^(?:(?:hey|yo|ok|okay|so|and|but|now|then|well|please|twisty|tell me|do you know|can you tell me|can you tell|can you tell if|can you see if|could you tell me|i wonder|i want to know) )*"
_MOVES = r"(?:get|go|drive|turn|back|park|move|reach|line up|leave|come|steer|navigate|pass|follow|cross|approach|reverse|head|squeeze|fit|make it|raise|lower|avoid|escape|face|return|exit|enter|bring|take)"

# A drive that he thinks through, which is not an order: orders never come here.
_DRIVING = re.compile(_START + r"(?:"
                      r"(?:how|where|which way|which direction|what way|what route|what path) (?:would|should|could|might) you (?:\w+ )?" + _MOVES + r"\b"
                      r"|what (?:would|should|could) you do (?:to|if|when|before|after|so)\b.*\b(?:" + _MOVES + r"|way|path|door|doorway|wall|chair|corner|block\w*)\b"
                      r"|(?:what|which|how many) (?:moves?|steps?|turns?|route|path|way)\b.*\b(?:you|to|through|around)\b.*\b(?:the|a|this|that|here|there|back|out)\b"
                      r"|(?:what is your plan|give me (?:the|a few|some) steps|(?:tell|show) me how you would)\b.*\b" + _MOVES[:-1] + r"|getting|going|driving)\b|(?:if|when|suppose)\b.* how would you " + _MOVES + r"\b"
                      r"|plan\b.*\b(?:" + _MOVES + r"|route|way|path|drive|trip|course|moves?|steps?|turns?)\b)")

# What is around him, although no word of the camera is in it.
_VIEW = re.compile(_START + r"(?:"
                   r"(?:is|are|did|does|was|has|have) .*\b(?:outside|out there|over there|in here|in the (?:room|kitchen|hallway|hall|yard|garage|corner)|in (?:your|the) way|in front of (?:you|us|me)|behind (?:you|me|us)|next to (?:you|me|us)|near (?:you|me|us)|around (?:you|us|here))"
                   r"|(?:anything|anyone|anybody|somebody|someone|something)\b.*\b(?:in|on|at|by|near|behind|around|there|here|outside)\b"
                   r"|what (?:does|do|did) (?:it|that|this|these|those|he|she|they) (?:say|read|show)\b(?! (?:about|if|when)\b)|what (?:kind|sort|type|brand|make|model|size) of .+ (?:is|are) (?:that|this|these|those|he|she)\b"
                   r"|(?:is|are) (?:the|my|his|her|our) (?!sun\b|moon\b|earth\b|sky\b|ocean\b|robot\b|universe\b|world\b)(?:\w+ ){1,3}(?:(?:on|in|by|at|under|near|behind|next to|beside|inside|against) (?:the|my|his|her|our|your|there|here|it)\b.*|up|down|open|closed|shut|on|off|full|empty|dirty|clean|wet|messy|here|there|home|back)$"
                   r"|(?:what|who|which|how|is|are|do|does|can you tell)\b.*\b(?:(?:these|those) (?!days\b|people who\b)\w+|(?:on|in|by|behind|under|near) that \w+)\b(?! (?:mean|called)\b)|who is (?:sitting|standing|lying|sleeping|waiting|coming|walking|talking)\b|how (?:do|does) (?:i|my .+|this|it|he|she) look\b"
                   r"|who (?:left|put|moved|took|broke|spilled|dropped|opened|closed)\b|what happened to (?:the|my|that|this)\b|what do you (?:make of|notice about|think of) (?:this|that|me|these|those)\b|(?:which|what) \w+ (?:is|are|looks?) (?:broken|open|closed|empty|full|dirty|clean|missing|on|off|free|taken)$|is (?:that|this) (?:a|an|my|your|his|her|the)\b"
                   r"|(?:did|has|is|was) (?:somebody|someone|anybody|anyone)\b|how many (?!(?:continents|countries|states|planets|oceans|days|months|weeks|hours|minutes|seconds|letters|languages|inches|feet|ounces|stars|galaxies|elements|bones)\b).+ are there$|(?:is|are) (?:the|my|that|this|his|her|our) (?:\w+ )?(?:asleep|awake|sleeping|sitting|standing|lying|moving|broken|burning|boiling|crying|eating|hiding)\b"
                   r"|what(?: is|s|'s) (?:going on|happening)\b|who(?: is|s|'s) (?:here|there|that|this|at the|in the|on the|by the|near|next to|behind|with)\b|who just\b|what just (?:moved|fell|happened)\b"
                   r"|what (?:is|are) (?:he|she|they|the (?:people|man|woman|person|kids?|dog|cat)|that (?:person|man|woman|guy|dog|cat)|this (?:person|man|woman)) (?:doing|wearing|holding|carrying|eating|reading|looking)\b)")

_DRAW = re.compile(_START + r"(?:(?:can|could|would) you )?(?:please )?(?:(?:box|frame|circle|mark|outline|label|tag|locate) (?:the|my|all|every|each|any|that|this|his|her|anything|everything|both)\b"
                   r"|put (?:a|an|some) (?:box|circle|arrow|label|line|mark|frame|name|dot)\b|trace (?:the|my|a|around)\b|show me (?:the|my) (?:\w+ )?(?!way\b|time\b|news\b|weather\b|picture\b|video\b|camera\b|view\b|room\b)\w+$|find (?:my|the|his|her|our|a|all)\b|where did (?:i|we|he|she) (?:put|leave|drop|lose|set)\b|show me .+ on the (?:video|screen|picture|camera)$|(?:show|tell) me where (?:my|the|his|her|our)\b"
                   r"|(?:remove|erase|clear|delete|take|wipe|get rid of) (?:away |off )?(?:all )?(?:the |those |these |your |that )?(?:overlays?|drawings?|boxes|box|circles?|arrows?|lines?|labels?|marks?|markings?)\b)")

# Something about the world, for which he needs no eyes.
_KNOWLEDGE = re.compile(_START + r"(?:"
                        r"who (?:was|were|invented|discovered|wrote|painted|founded|won|sang|composed|designed|directed|played|first|is the (?:president|king|queen|author|richest|tallest|fastest|oldest|inventor|best))\b"
                        r"|what (?:is|are|was|were) (?:a|an)\b|what (?:is|are|was) the (?:meaning|difference|definition|capital|opposite|plural|population|formula|name of the|purpose of|point of|\w+est|best|most|speed of|boiling|melting|freezing|square|cube|chemical)\b"
                        r"|what (?:does|do|did) (?!(?:the|this|that|these|those|it|he|she|they|you|your|my|his|her|we|i)\b).+|what does (?:the (?:word|phrase|term|name)|it mean)\b.*|what do you call (?:a|an|the)\b|what (?:makes|causes)\b|what year\b|what happens (?:when|if) (?:a|an|water|people|we|ice|metal|you (?:mix|heat|freeze|boil|put|add|drop))\b"
                        r"|when (?:was|were|did|do|does|is) (?!you)|why (?:do|does|did|is|are|was|were) (?!you|there|it |he |she |that|this|these|those)"
                        r"|how (?:do|does|did|can|are|is) (?!you\b|i\b|it\b|he\b|she\b|this\b|that\b|the\b|we\b|your\b)[a-z]+|how (?:do|does|did) the\b.*\b(?:work|fly|form|grow|live)|how (?:do|can|should|would) (?:i|we|people)\b|how to\b"
                        r"|how do you (?:make|spell|say|cook|bake|boil|get|play|write|pronounce|fix|clean|build|draw|remove|calculate|solve|tie|grow|use|convert|prepare|change|ride|open)\b"
                        r"|how (?:many|much|long|far|big|old|tall|fast|deep|hot|cold|heavy)\b.*\b(?:in an?|does an?|is an?|do (?:people|cats|dogs|elephants|\w+s)|from .+ to|on earth|in the world|weigh|live)\b"
                        r"|(?:translate|spell|define|convert|calculate|recommend|explain)\b)")
_HERE = re.compile(r"\b(?:here|there|this|that|these|those|you see|wearing|holding|in front|behind)\b")

# An ability, a part or a trait of his. Not what he is asked to do ("can you help me"), nor what he thinks or sees at the moment.
_ASKED = r"(?:please|help|tell|give|show|read|look|explain|write|spell|translate|describe|check|find|circle|draw|point|put|mark|label|highlight|outline|box|frame|locate|recommend|suggest|name|count|list|calculate|make|bring|get|take|wait|stop|turn off|play|sing|remind|call|say|repeat|see|watch|guess|imagine|believe|teach|compare|convert|solve|zoom)"
_HIMSELF = re.compile(_START + r"(?:"
                      r"(?:can|could|will|are you able to|do you) (?:you )?(?:(?:ever|also|really|even|always|already|just|actually) )?(?:climb|hear|listen|record|recognize|learn|sleep|dream|eat|drink|charge|swim|fly|dance|drive(?! (?:at|when|with) \d)|move|walk|run|lift|carry|feel|get|need|have|use|talk|speak|understand|remember (?:what|things|people|me|faces|everything)|know (?:who you are|how to|your|where you)|store|save|keep|turn|go|fit|break|work|avoid|follow|measure|map|navigate|pick|grab|hold|weigh|detect|sense|notice|see (?:in|at|behind|color|well|everything|without|through|far)|like being|lie|die|think for)\b"
                      r"|are you (?!there\b|ready\b|ok|okay|sure|kidding|serious|joking|looking|seeing|coming|going|listening to|watching|done|busy|talking to)\w+|(?:were|was|is|did) you\b"
                      r"|(?:what|which|who|where|when|why|how)\b.*\b(?:are|were) you\b(?! (?:looking|seeing|doing|talking|watching|pointing|feeling|today|going))"
                      r"|(?:what|which|how many|how much|how old|how big|how tall|how fast|how long|how far|how heavy|how strong|how smart|how loud|how wide|how high|how well|how often|what kind|what sort)\b.*\b(?:do|can|did|does|could) you (?:\w+ )?(?:have|use|weigh|go|drive|run|need|last|know how|carry|lift|see (?:with|at|in|when)|hear|talk|speak|work|like being|learn|remember|understand|do|charge|cost|measure|reach|move|travel|turn|sleep|eat|know)\b(?! (?:about|of)\b)"
                      r"|how (?:do|did|can|does) you (?:\w+ )?(?:learn|work|see|hear|move|find your|find out|stop yourself|recognize|recognise|steer|drive|feel|talk|speak|think|listen|know|turn|sense|measure|avoid|navigate|decide|remember|understand|balance|keep|charge|get (?:your|smarter|around|better)|communicate|notice|detect|power)\b"
                      r"|where (?:do|did|can) you (?:\w+ )?(?:keep|store|save|live|come|sleep|charge|get|learn|think|put|go at)\b|when (?:do|did|were|was) you\b|who (?:made|built|created|programmed|owns|designed|trained|assembled|named|taught) you\b"
                      r"|why (?:are|do|did|can't|cant|don't|dont) you\b"
                      r"|(?:what|how|where|which|is|are|do|does|can|who|when|why)\b.*\byour (?!way\b|left\b|right\b|view\b|opinion\b|favorite\b|picture\b|front\b)\w+"
                      r"|(?:how|what|where|when) (?:do|can|should|must|would|could) i\b.*\b(?:you|yourself)\b(?! (?:mean|think|see))|what (?:happens|should i do) (?:if|when) (?:i|you)\b.*\b(?:you|guide|button|estop|e stop|bumper|controller|joystick)\b"
                      r"|(?:what|who) (?:is|s|'s) twisty\b|is (?:this|the) (?:thing|robot|machine)\b(?!.*\b(?:on|in|near) the\b)|why (?:is|was|are|does|did) (?:twisty|the robot)\b"
                      r"|(?:what|which)\b.* (?:are|is) (?:on|in|inside) you\b|is it (?:safe|ok|okay|bad|dangerous|possible|hard|easy|difficult|legal) to .*\b(?:you|yourself)\b"
                      r"|(?:do )?you (?:have|got|have got) (?:any|a)\b|what is your name\b|do you know who i am\b"
                      r"|(?:what|which|who|how|where|when|why|can|could|may|will|is|does|do|explain)\b(?! you\b).*(?<!in front of)(?<!behind)(?<!next to)(?<!near)(?<!call)(?<!about)(?<!see)(?<!thank)(?<!love) (?:you|yourself)$"
                      r"|(?:how long|what|where|how many|how often|why) have you\b|have you (?:ever|been|got)\b|will you (?:hurt|ever|break|remember|be|always|run|fall|stop when)\b|what makes you\b|who do you (?:belong|work|listen|answer)\b|.*\byou(?:'ve| have) ever\b|explain how you\b"
                      r"|what (?:are|is) you\b|is twisty\b|do you\b.*\b(?:yourself|itself)\b)")
_HE = re.compile(r"\b(can|does|is|has|did|will) (?:he|it)(?= (?:lift|climb|see|hear|talk|speak|drive|move|weigh|work|learn|carry|have|need|use|run|charge|recognize|follow|think|know|feel|sleep|listen|remember)\b)")
_ROBOT = re.compile(r"\b(?:the|this|that) robot\b(?= (?:running|made|built|able|called|powered|safe|heavy|smart|alive))")


def plain(text):
    """Without capitals, signs and "the robot"."""
    t = re.sub(r"^you got\b", "do you have", training_sets.as_you(text))
    t = re.sub(r"\b(what|who|where|how|there|it|that|he|she)(?:'s|s(?=\s))(?<!its)", r"\1 is", t)
    t = re.sub(r"^((?:\w+ )*?)(?:if |whether )?(the|my) (\w+)'s (?=(?:open|closed|on|off|in|by|at|here|there|up|down|empty|full)\b)", r"\1is \2 \3 ", t)
    t = _HE.sub(lambda m: {"can": "can you", "will": "will you", "did": "did you", "is": "are you"}.get(m.group(1), "do you"), t)
    t = _ROBOT.sub("you", t)
    t = re.sub(r"\bis you\b", "are you", t)
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", t).split())


def kind(text):
    """One of the five, or None when the build of the sentence doesn't tell."""
    t = plain(text)
    if not t:
        return None
    if _DRIVING.match(t):
        return DRIVING
    if _DRAW.match(t):
        return DRAW
    if _VIEW.match(t):
        return VIEW
    if _HIMSELF.match(t) and not re.match(_START + r"how are you\b", t) and not re.match(_START + r"(?:can|could|will|would) you " + _ASKED + r"\b(?! (?:stairs|in the dark))", t):
        return HIMSELF
    if _KNOWLEDGE.match(t) and not _HERE.search(t):
        return KNOWLEDGE
    return None
