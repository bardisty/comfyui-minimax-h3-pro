"""Helpers for H3's Context-IR prompt format. MiniMax's own rewriter, H3-Context-IR, is unreleased, so a local
vision LLM or Claude stands in for it here. Field names, instruction wording and section order follow MiniMax's
official prompt guide.
"""

import math
import re

FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")

I2VA_LINE = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
FL2VA_LINE = ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second "
              "mark of the target video; Picture 2 (from Shot {shot}) aligns with the {seconds:.2f}-second mark of the target video.")
L2VA_LINE = ("How the reference pictures align with the target video — <Picture 1> (from [Shot {shot}]) aligns with the "
             "{seconds:.2f}-second mark of the target video.")

# matched loosely, so that an alignment line that was edited by hand or written by an LLM still gets replaced
_ALIGN_RE = re.compile(r"^\s*(For the target video, at [\d.]+ seconds|How the reference pictures align with the target video)[^\n]*\n*",
                       re.IGNORECASE)
_SHOT_RE = re.compile(r"\[Shot (\d+)\]")
_CUT_RE = re.compile(r"\[Shot (\d+)\]\s*At (\d+):(\d+(?:\.\d+)?)")
_NEGATIVE_RE = re.compile(r"\b(no|not|\w+n['’]t|do not|never|without|avoid|nothing)\b[^.,;\n]{0,40}", re.IGNORECASE)
_FIELD_RE = re.compile(r"^\s*(integrated_multimodal_description|overall_soundscape|non_diegetic_music)\s*:", re.MULTILINE)
_CLEAN_PREFIX_RE = re.compile(r"^\s*(%s)\s*:\s*" % "|".join(FIELDS))
_CLEAN_NL_RE = re.compile(r"[ \t]*\n+[ \t]*")
_DESC_PREFIX_RE = re.compile(r"^\s*integrated_multimodal_description\s*:")
_FENCE_RE = re.compile(r"```[a-zA-Z]*\n(.*?)```", re.DOTALL)
_SPEAKER_RE = re.compile(r"^([A-Za-z][^:\"“\[\]]{0,40}):\s+(.+)$")
_LANG_RE = re.compile(r"^\[([A-Za-z]+)[^\]]*\]\s*(.+)$")
_SPOKEN_RE = re.compile(r"<d>.*?</d>", re.DOTALL)
_LANG_TAG_RE = re.compile(r"</?d>|\[[^\]]*\]")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
# fast speech, in words and in Chinese, Japanese or Korean characters a second: conversation is nearer 2.5 and 5
FAST_WORDS, FAST_CHARACTERS = 3.3, 7.0


_QUOTED_RE = re.compile(r'"[^"\n]*"|“[^”\n]*”')


def negatives(text):
    """Negative phrases outside the spoken lines and quoted on-screen text, which are copied word for word."""
    return sorted({m.group(0).strip() for m in _NEGATIVE_RE.finditer(_QUOTED_RE.sub(".", _SPOKEN_RE.sub(".", text)))})


def task_mode(has_first, has_last):
    if has_first and has_last:
        return "fl2va"
    if has_first:
        return "i2va"
    if has_last:
        return "l2va"
    return "t2va"


def prompt_mode(prompt):
    """The task a Context-IR prompt was written for, read from its alignment line, or None when it isn't one."""
    head = (prompt or "").lstrip()
    first = head.split("\n", 1)[0]
    if first.startswith("For the target video, at"):
        return "i2va"
    if first.startswith("How the reference pictures align"):
        return "fl2va" if "Picture 2" in first else "l2va"
    if first.startswith("integrated_multimodal_description:"):
        return "t2va"
    return None


def last_shot(text):
    shots = [int(n) for n in _SHOT_RE.findall(text)]
    return max(shots) if shots else 1


def alignment_line(mode, seconds, shot=1):
    if mode == "i2va":
        return I2VA_LINE
    if mode == "fl2va":
        return FL2VA_LINE.format(shot=shot, seconds=seconds)
    if mode == "l2va":
        return L2VA_LINE.format(shot=shot, seconds=seconds)
    return ""


def strip_wrapping(text):
    text = text.strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    starts = [i for i in (text.find(m) for m in ("For the target video", "How the reference pictures",
                                                 "integrated_multimodal_description:")) if i >= 0]
    if starts:
        text = text[min(starts):]
    return text.strip()


_MUSIC_RE = re.compile(r"\b(music|musical|score|soundtrack|song|melod\w*|piano|guitar|violin|cello|strings|orchestra\w*|"
                       r"synth\w*|drums?|percussion)\b", re.IGNORECASE)


def missing_fields(text):
    """The fields a writer's reply has to have for H3 to get a prompt: the description, with text in it, and the
    soundscape after it, which a reply that was cut off lacks. A reply without music is fine (it becomes N/A)."""
    found = parse_fields(text) if _FIELD_RE.search(_ALIGN_RE.sub("", strip_wrapping(text), count=1)) else {}
    return [f for f in FIELDS[:2] if f not in found or (f == FIELDS[0] and not found[f])]


def lint(prompt, mode, seconds, sound=None, lines=None):
    """Warnings for prompt problems that lower quality without raising any error."""
    warnings = []
    present = _FIELD_RE.findall(prompt)
    missing = [f for f in FIELDS if f not in present]
    if missing:
        warnings.append("missing field(s): " + ", ".join(missing))
    elif list(present) != list(FIELDS):
        warnings.append("fields out of order; expected " + " -> ".join(FIELDS))
    last = 0.0
    for shot, mm, ss in _CUT_RE.findall(prompt):
        t = int(mm) * 60 + float(ss)
        if t <= last:
            warnings.append("[Shot %s] cut time %.3fs does not increase" % (shot, t))
        if t >= seconds:
            warnings.append("[Shot %s] cut time %.3fs is past the video's %.3fs" % (shot, t, seconds))
        last = t
    desc = prompt.split("overall_soundscape:")[0]
    # every field reaches H3's conditioning, the soundscape included, so negatives are looked for in all of them
    body = _ALIGN_RE.sub("", prompt, count=1)
    found = negatives(body)
    if found:
        warnings.append("negative phrasing reaches the positive conditioning (there is no negative prompt): "
                        + "; ".join(found[:6]))
    words = len(_DESC_PREFIX_RE.sub("", _ALIGN_RE.sub("", desc, count=1).strip()).split())
    floor = 180 if mode == "t2va" else 250
    if words < floor:
        warnings.append("description is %d words; H3 does best with dense prompts (~%d-550)" % (words, floor))
    if mode in ("i2va", "fl2va") and "Picture 1" not in _ALIGN_RE.sub("", desc, count=1):
        warnings.append("the description never refers to Picture 1")
    if sound is not None and not SOUND_MODES[sound]["music"]:
        hits = sorted({m.group(0).lower() for m in _MUSIC_RE.finditer(body.split("non_diegetic_music:")[0])})
        if hits:
            warnings.append("music is off but the description/soundscape mentions: " + ", ".join(hits))
    warnings += dialogue_warnings(prompt, lines)
    warnings += speech_warnings(prompt, sound, seconds)
    return warnings


def dialogue_warnings(prompt, lines):
    """The user's lines that H3 wouldn't speak as given. It speaks what is inside <d>...</d>; plain quotes are how its
    prompts mark text that is visible in the picture."""
    prompt = prompt.replace("’", "'")  # an LLM may curl a straight apostrophe
    spoken, warnings = " ".join(_SPOKEN_RE.findall(prompt)), []
    for line in lines or []:
        text = line["text"].replace("’", "'")
        if text not in spoken:
            problem = "isn't marked as speech (<d>...</d>)" if text in prompt else "is missing or reworded"
            warnings.append("dialogue line %d %s: %s" % (line["n"], problem, line["text"][:60]))
    at = 0
    for line in [] if warnings else lines or []:
        at = spoken.find(line["text"].replace("’", "'"), at)
        if at < 0:
            return ["dialogue lines are spoken in another order than yours"]
        at += len(line["text"])
    return warnings


def name_languages(lines):
    """The user's lines for a local LLM, which can't be trusted to name a language itself. A line that doesn't is English
    when it has one of the common words that only English has, and otherwise in the one language that the other lines are
    in. A line that is still unclear keeps an empty language."""
    named = [item["language"] or ("English" if _ENGLISH_RE.search(item["text"].replace("’", "'")) else "") for item in lines]
    spoken = set(named) - {""}
    other = spoken.pop() if len(spoken) == 1 else ""
    return [dict(item, language=language or other) for item, language in zip(lines, named)]


def tag_speech(description, lines):
    """Put the user's lines that a writer left in plain quotes into <d>[Language] ...</d>. Only lines that name their
    language, since the tag needs it. -> (the description, how many lines were tagged)"""
    tagged = 0
    for line in lines:
        if not line["language"] or line["text"] in " ".join(_SPOKEN_RE.findall(description)):
            continue
        # an LLM may curl a straight apostrophe, and end the quote with a comma or nothing where the line has a period
        words = re.sub("['’]", "['’]", re.escape(line["text"].rstrip(".,"))) + "[.,]?"
        speech = "<d>[%s] %s</d>" % (line["language"], line["text"])
        quoted = r"[\"“‘']\s*(?:\[[^\]]*\]\s*)?%s\s*[\"”’']" % words
        description, found = re.subn(quoted, lambda _: speech, description, count=1)
        tagged += found
    return description, tagged


def speech_seconds(prompt):
    """(word count, about how long the prompt's spoken lines take when said fast). Chinese, Japanese and Korean count
    by character; a script written without spaces that isn't one of those counts as few words, so it never looks long."""
    spoken = " ".join(_LANG_TAG_RE.sub(" ", s) for s in _SPOKEN_RE.findall(prompt))
    characters = len(_CJK_RE.findall(spoken))
    # split at spaces, not with \w, which breaks Hindi and Thai words at their vowel signs
    words = sum(any(c.isalnum() for c in w) for w in _CJK_RE.sub(" ", spoken).split())
    return words + characters, words / FAST_WORDS + characters / FAST_CHARACTERS


def speech_warnings(prompt, sound, seconds):
    """The sound setting only replaces the soundscape and music fields; spoken lines in the description stay."""
    if "<d>" not in prompt:
        return []
    if sound == "silent":
        return ["sound is silent, but the prompt has spoken lines (<d>...</d>), and H3 will still voice them; remove "
                "them for a silent video"]
    words, needed = speech_seconds(prompt)
    if needed > seconds:
        return ["the dialogue may not fit: %d spoken words take about %.0f s even said fast, and the clip is %.1f s; "
                "shorten the lines or raise seconds on Canvas & Timing" % (words, math.ceil(needed), seconds)]
    return []


INTRO = """You are H3-Context-IR, the prompt rewriter that runs in front of the MiniMax H3 audio-video generation model. You turn a user's loose idea (plus the keyframe images you are shown) into the structured intermediate representation the model was trained on. The model reads your output literally: every word becomes conditioning. There is no negative prompt."""

TEXT_FORMAT = """OUTPUT FORMAT (exactly this, nothing before or after, no markdown, no commentary):
<alignment line given by the user message, copied verbatim; omit it when the user message says there is none>
<blank line>
integrated_multimodal_description: [Shot 1] ...
<blank line>
overall_soundscape: ...
<blank line>
non_diegetic_music: ..."""

JSON_FORMAT = """OUTPUT: a JSON object with the three fields integrated_multimodal_description, overall_soundscape and non_diegetic_music. Each value is only that field's text: no field name and no alignment line (code adds both). integrated_multimodal_description starts with "[Shot 1] "."""

RULES = """integrated_multimodal_description (the main body, one paragraph per shot, shots in order):
- Open [Shot 1] with the visual style and initial composition, e.g. "[Shot 1] Live-action, cinematic, a medium shot frames ...". For keyframe tasks derive the style from the image (live-action photo, 2D-animated, 3D CG, claymation, watercolor, vintage film ...), never from the user's wording alone.
- Image-to-video (first frame given): the shot starts exactly on <Picture 1>. First inventory what is actually in the image: subjects (age, hair, face, clothing with colors and materials), their pose and position in frame, props, setting, spatial layout, lighting direction and color, lens look. State that appearance, clothing and layout are preserved. Then describe the motion: first-frame anchor -> action onset -> continuous development -> result or reaction. Motion must be physically plausible and continuous from the pose in the image.
- First-and-last frame: describe the path between Picture 1 (opening) and Picture 2 (ending): how the subject moves, how poses, objects, composition and light change, narrowing toward the final state, which is reached at the end of the final shot. Prefer a single shot.
- Last frame only: infer a plausible earlier state and converge onto <Picture 1> at the end of the final shot.
- [Shot 1] has no timestamp. Later shots start with "At MM:SS.mmm, the camera cuts to ..." with strictly increasing times inside the video duration. Add a cut only when it brings new information (subject, space, state, viewpoint, time); otherwise move the camera. Unless the user asks for cuts, use one shot for clips up to ~6 seconds.
- Camera motion = type + amplitude + speed, written as a natural sentence: "The camera pushes in with small amplitude at slow speed toward her hands." Types: zoom in/out, push in/pull out, pan left/right, truck left/right, tilt up/down, pedestal up/down, arc shot, tracking shot, static shot, shakes slightly/strongly, POV, rolls clockwise/counterclockwise. Amplitude: with small amplitude / with large amplitude. Speed: at slow speed / at fast speed. Omit medium amplitude and normal speed.
- Speech or singing: give each vocalizing person a stable ID (S1), (S2) at first appearance with identifying traits (age, gender, voice timbre, pace, accent) OUTSIDE the tags; inside the tags put only the language tag and the exact words: The tired man with a low, gravelly voice (S1) says: <d>[English] We should go.</d>  Use the user's dialogue verbatim; never invent dialogue the user did not ask for. Voiceover: "says in an off-screen voiceover:" followed by a statement that the on-screen character's lips remain closed.
- On-screen text: quote it verbatim in double quotes.
- Describe only what is visible or audible. No feelings, intentions, symbolism, or adjectives about how the scene feels. Phrase everything positively: instead of "no camera movement" write "The camera holds a static shot"; instead of "she doesn't change" write "preserving her appearance". Never write words like no, not, without, avoid, never.
- Be dense and concrete: at least 320 words for this field (aim for 350-500). Spend them on the frame inventory and on the motion itself: which body parts move, in what order, how fabric, hair, light and background elements respond, and how the shot ends.

overall_soundscape: 1-4 sentences in one paragraph: ambient sound, physical action sounds, non-verbal human sounds (breathing, footsteps, fabric, rain, traffic, clinks). Never repeat dialogue, singing or diegetic music. "N/A" only when the sound setting says silent or music only.

non_diegetic_music: 1-3 sentences on background score only the audience hears: instrumentation, tempo, rhythm, dynamic changes. No mood words, no emotional explanation. "N/A" whenever the sound setting excludes music: then music appears nowhere in the prompt, not even as a passing mention.

Follow the sound, camera, motion and dialogue settings in the user message exactly; they override the idea where the two conflict.

Write in English, regardless of the user's language (except quoted dialogue and on-screen text, kept verbatim)."""

def system_prompt(structured):
    """A local LLM gets the compact rules and writes the IR as text. Claude also gets MiniMax's full guide as a
    reference and returns the fields as JSON.
    """
    if not structured:
        return "\n\n".join([INTRO, TEXT_FORMAT, RULES])
    from . import guides
    guide = guides.load("base")
    return "\n\n".join([INTRO, JSON_FORMAT, RULES,
                        "REFERENCE: MiniMax's official prompt writing guide. Where it shows a full prompt, the alignment "
                        "line and field names are added by code; you return only the field values.\n\n" + guide])


SOUND_MODES = {
    "effects & ambience, no music": {"music": False, "soundscape": True,
        "text": "Sound: sound effects and ambience only. non_diegetic_music is N/A. Describe the ambient sound of the "
                "place and the sound of each physical action; music appears nowhere in the prompt."},
    "auto": {"music": True, "soundscape": True,
        "text": "Sound: natural sound. Add background music only when the idea asks for it or the scene is quiet "
                "and posed with little natural sound; otherwise non_diegetic_music is N/A."},
    "effects & ambience + music": {"music": True, "soundscape": True,
        "text": "Sound: natural sound plus background music."},
    "music only": {"music": True, "soundscape": False,
        "text": "Sound: background music only. overall_soundscape is N/A."},
    "silent": {"music": False, "soundscape": False,
        "text": "Sound: completely silent. overall_soundscape and non_diegetic_music are both N/A."},
}

CAMERA_MODES = ["auto", "static", "push in", "pull out", "zoom in", "zoom out", "pan left", "pan right", "truck left",
                "truck right", "tilt up", "tilt down", "pedestal up", "pedestal down", "arc shot", "tracking shot",
                "handheld (shakes slightly)"]

MOTION_MODES = {
    "auto": None,
    "subtle": "Subtle: a living photograph. Small natural movements only: breathing, blinking, a slight turn of the "
              "head, hair and clothing stirring, light and background elements moving gently. Subjects keep their pose.",
    "natural": "Natural: everyday movement that continues the moment: gestures, glances, small shifts of weight, "
               "handling the objects already in the frame. Subjects stay roughly in place.",
    "dynamic": "Dynamic: energetic, clearly visible action: bigger gestures, steps, turns, objects in motion, "
               "while identities and the setting stay consistent.",
}


# common words of spoken English that French, German, Spanish, Italian, Portuguese and Dutch don't have
_ENGLISH_RE = re.compile(
    r"\b(?:the|and|you|your|you're|you'll|this|that|that's|these|those|what|what's|with|have|haven't|it's|i'm|i'll|i've|i'd|"
    r"we'll|we're|don't|doesn't|didn't|can't|won't|isn't|not|my|they|she|where|when|why|how|there|here|yes|hello|please|"
    r"know|think|just|never|always|could|would|should|again|tonight|today|tomorrow|good|sorry|thank|thanks|"
    r"were|from|about|right|okay)\b", re.IGNORECASE)


def parse_dialogue(text):
    """Rows like 'girl: Look, it's melting!' or '[French] De tout mon amour.' -> [{n, speaker, language, text}].
    The words are kept verbatim; only wrapping quotes are removed."""
    out = []
    for raw in (text or "").splitlines():
        s = raw.strip()
        if not s:
            continue
        speaker = language = None
        m = _SPEAKER_RE.match(s)
        if m:
            speaker, s = m.group(1).strip(), m.group(2).strip()
        m = _LANG_RE.match(s)
        if m:
            language, s = m.group(1).capitalize(), m.group(2).strip()
        if len(s) >= 2 and s[0] in "\"“" and s[-1] in "\"”":
            s = s[1:-1].strip()
        out.append({"n": len(out) + 1, "speaker": speaker, "language": language, "text": s})
    return out


def lines_to_copy(lines):
    """The dialogue for a local LLM, ready to copy, after name_languages. It goes at the end of the request: a small
    model follows what it read last, and with the scene there it often described the scene and left the lines out."""
    rows = []
    for item in lines:
        speaker = item.get("speaker") or "a speaker of your choice"
        if item.get("speaker") and speaker.lower().split()[0] not in ("the", "a", "an"):
            speaker = "the " + speaker
        rows.append("%s: <d>[%s] %s</d>" % (speaker[:1].upper() + speaker[1:], item["language"], item["text"]))
    which = {1: "this line", 2: "both of these lines, in this order"}.get(
        len(rows), "all %d of these lines, in this order" % len(rows))
    return ("Dialogue: people speak in this video. The description must contain %s, copied exactly with the <d> tags, at "
            "the moment it is spoken, with the speaker's ID and voice outside the tags. H3 speaks only the words inside the "
            "tags, so write them out instead of saying that someone speaks.\n%s" % (which, "\n".join(rows)))


def user_message(idea, mode, seconds, frames, width, height, sound="auto", music_hint="", camera="auto",
                 motion="auto", lines=None, structured=False, copy_lines=None):
    """The request for one scene. structured is for Claude. copy_lines is for a local LLM and leaves the dialogue to the
    end, as lines_to_copy; ref_ir, which adds more after this, passes it and ends with the lines itself."""
    line = alignment_line(mode, seconds, shot=1)
    task = {
        "t2va": "text-to-video (no keyframes)",
        "i2va": "image-to-video: the attached image is <Picture 1>, the exact first frame at 0.00 s",
        "fl2va": "first-and-last-frame: the first attached image is Picture 1 (first frame, 0.00 s), the second is Picture 2 (last frame)",
        "l2va": "last-frame: the attached image is <Picture 1>, the exact last frame",
    }[mode]
    parts = ["Task: " + task + ".",
             "Video: %.3f seconds (%d frames at 24 fps), %dx%d canvas." % (seconds, frames, width, height)]
    if not structured:
        parts.append(("Alignment line (copy verbatim as the first line; if you use more than one shot, change the shot "
                      "number to the final shot): " + line) if line else
                     "Alignment line: none (text-to-video starts directly with integrated_multimodal_description).")
    parts.append("Length: integrated_multimodal_description must be at least %d words." % (200 if mode == "t2va" else 320))
    sound_text = SOUND_MODES[sound]["text"]
    if SOUND_MODES[sound]["music"] and music_hint.strip():
        sound_text += " Music direction: " + music_hint.strip()
    parts.append(sound_text)
    parts.append("Camera: your choice; a small, slow move or a static shot usually suits a single keyframe."
                 if camera == "auto" else
                 "Camera: %s (already decided; write it as type + amplitude + speed)." % camera)
    if MOTION_MODES.get(motion):
        parts.append("Motion: " + MOTION_MODES[motion])
    if lines and structured and not copy_lines:
        rows = []
        for item in lines:
            speaker = item.get("speaker")
            if speaker:
                article = "" if speaker.lower().split()[0] in ("the", "a", "an") else "the "
                who = "spoken by %s%s" % (article, speaker)
            else:
                who = "speaker of your choice"
            lang = item.get("language") or "the language of the words"
            rows.append('Line %d: "%s" (%s, language tag: %s)' % (item["n"], item["text"], who, lang))
        parts.append("Dialogue: these lines are spoken, in this order, each exactly as written inside "
                     "<d>[Language] ...</d>, with the speaker's ID and voice outside the tags:\n" + "\n".join(rows))
    elif not lines:
        parts.append("Dialogue: nobody speaks words (laughing, sighing and other non-verbal sounds are fine).")
    parts.append("User idea: " + (idea.strip() or "Bring the image to life with natural motion that fits the scene."))
    if lines and not structured:
        parts.append(lines_to_copy(lines))
    return "\n".join(parts)


def _clean(value):
    value = _CLEAN_PREFIX_RE.sub("", str(value or "").strip())
    return _CLEAN_NL_RE.sub(" ", value).strip()


def parse_fields(text):
    body = _ALIGN_RE.sub("", strip_wrapping(text), count=1)
    marks = list(_FIELD_RE.finditer(body))
    if not marks:
        return {"integrated_multimodal_description": _clean(body)}
    out = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        out.setdefault(m.group(1), _clean(body[m.end():end]))
    return out


def enforce_sound(fields, sound):
    """The sound setting decides the music and soundscape fields, whatever the LLM wrote."""
    fields = dict(fields)
    mode = SOUND_MODES[sound]
    if not mode["music"]:
        fields["non_diegetic_music"] = "N/A"
    if not mode["soundscape"]:
        fields["overall_soundscape"] = "N/A"
    return fields


def assemble(fields, mode, seconds):
    desc = _clean(fields.get("integrated_multimodal_description"))
    if not desc.startswith("[Shot 1]"):
        desc = "[Shot 1] " + desc
    body = "integrated_multimodal_description: %s\n\noverall_soundscape: %s\n\nnon_diegetic_music: %s" % (
        desc, _clean(fields.get("overall_soundscape")) or "N/A", _clean(fields.get("non_diegetic_music")) or "N/A")
    line = alignment_line(mode, seconds, last_shot(body))
    return (line + "\n\n" + body) if line else body
