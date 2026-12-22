"""Context-IR for the ref2va checkpoint: the first frame as <Picture 1> plus character references, in the six
sections of MiniMax's official order.
"""

import re

from . import context_ir

FIELDS = ("subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape",
          "non_diegetic_music")
_FIELD_RE = re.compile(r"^\s*(%s)\s*:" % "|".join(FIELDS), re.MULTILINE)
_CLEAN_PREFIX_RE = re.compile(r"^\s*(%s)\s*:\s*" % "|".join(FIELDS))
_LENGTH_RE = re.compile(r"Length: integrated_multimodal_description must be at least \d+ words\.")
_SECTION_RES = {f: re.compile(r"^%s:\s*(.*?)(?=^(?:%s):\s*$|\Z)" % (f, "|".join(FIELDS)), re.MULTILINE | re.DOTALL)
                for f in FIELDS}
VISIBLE_MARKERS = ("fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference")

SCHEMA = {
    "type": "object",
    "properties": {f: {"type": "string"} for f in FIELDS},
    "required": list(FIELDS),
    "additionalProperties": False,
}

INTRO = """You are H3-Context-IR in full-reference mode, the prompt rewriter in front of the MiniMax H3 ref2va audio-video model. The first attached image is <Picture 1>, the exact first frame of the target video. The other attached images are identity references for the characters (and sometimes the setting): their job is to keep faces, hair, build and clothing consistent through camera moves, cuts, close-ups and new angles. The model reads your output literally: every word becomes conditioning. There is no negative prompt."""

TEXT_FORMAT = """OUTPUT FORMAT (exactly these six sections in this order, nothing before or after, no markdown):
subject_definitions:
...
<blank line>
summary:
...
<blank line>
retention_analysis:
...
<blank line>
detailed_description:
...
<blank line>
overall_soundscape:
...
<blank line>
non_diegetic_music:
..."""

JSON_FORMAT = """OUTPUT: a JSON object with the six sections subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape and non_diegetic_music. Each value is only that section's text, without the section name (code adds the names)."""

RULES = """How to use the references:
- subject_definitions: one line per tracked item. <Picture 1> gets its own line: "<Picture 1> is the first frame of [Shot 1], showing ...". Each character is a <Subject N> whose definition cites every picture that shows them, including <Picture 1> and their identity references, e.g. "<Subject 1> is the woman in <Picture 1>, <Picture 2> and <Picture 3>, with ...", followed by the identifying features to keep: face shape, eye color, skin, hair color, length and style, build, every garment with colors and materials. Identity references never get standalone <Picture N> lines. Define the setting from <Picture 1> as its own <Subject N> when it matters.
- summary: one short paragraph starting with "[keyframe completion + reference generation] ", saying that the video starts from <Picture 1> and what happens, using only labels already defined.
- retention_analysis: one line per label, e.g. "<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - ..." and "<Picture 1> ([Shot 1] first frame): fully_preserved - ...". Markers come only from: fully_preserved, partially_preserved, attribute_transfer, weak_reference. Characters keep fully_preserved unless the idea changes them.
- detailed_description: one or two sentences establishing the visual style (derived from <Picture 1>), then the shots. [Shot 1] has no timestamp and begins from <Picture 1>: "[Shot 1] The shot begins from <Picture 1>. ...". Later shots start "[Shot N] At MM:SS.mmm, the camera cuts to ...", strictly increasing and inside the duration. At each character's first appearance in a shot, use the label and restate the identifying features from the references (face, eyes, hair, clothing) so a new angle or close-up renders the same person; give each character distinct, concrete features so faces are never cloned between people. Camera motion is type + amplitude + speed in natural sentences. Every clause is visible or audible. Phrase everything positively: never "no", "not", "without", "avoid", "never". 350-550 words for this section.
- Speech: stable (S1), (S2) IDs; a speaking subject is "<Subject N> (S1)"; words verbatim inside <d>[Language] ...</d>, delivery outside. Never invent dialogue the user did not give.
- overall_soundscape: 1-4 sentences of ambience, physical action sounds and non-verbal human sounds; "N/A" only when the sound setting says silent or music only.
- non_diegetic_music: 1-3 sentences of instrumentation, tempo, rhythm and dynamics, no mood words; "N/A" whenever the sound setting excludes music, and then music appears nowhere in the prompt.

Follow the sound, camera, motion and dialogue settings in the user message exactly; they override the idea where the two conflict. Write in English (dialogue and visible text stay verbatim)."""


def system_prompt(structured):
    if not structured:
        return "\n\n".join([INTRO, TEXT_FORMAT, RULES])
    from . import guides as g
    guides = [g.load("ref"), g.load("base")]
    return "\n\n".join([INTRO, JSON_FORMAT, RULES,
                        "REFERENCE 1: MiniMax's official full-reference prompt guide (section names are added by code).\n\n"
                        + guides[0],
                        "REFERENCE 2: MiniMax's base prompt guide, for shots, camera, speakers and sound.\n\n" + guides[1]])


def user_message(idea, seconds, frames, width, height, n_refs, notes, sound, music_hint, camera, motion, lines,
                 structured=True):
    base = context_ir.user_message(idea, "i2va", seconds, frames, width, height, sound, music_hint, camera, motion, lines,
                                   structured=True, copy_lines=not structured)
    # the base message describes an image-to-video task, so its task line is swapped for the reference layout
    body = _LENGTH_RE.sub("Length: detailed_description must be 350-550 words.", base.split("\n", 1)[1])
    refs = ", ".join("<Picture %d>" % (i + 2) for i in range(n_refs))
    if n_refs:
        task = ("Task: full-reference image-to-video. Attached in order: <Picture 1> is the exact first frame at 0.00 s; "
                "%s %s identity reference%s for the characters." % (refs, "is an" if n_refs == 1 else "are",
                                                                      "" if n_refs == 1 else "s"))
    else:
        task = ("Task: full-reference image-to-video. The attached image is <Picture 1>, the exact first frame at 0.00 s; "
                "it is also the only reference for every character, so define each person from it in detail.")
    out = task + "\n" + body
    if notes.strip():
        out += "\nReference notes from the user (who is who): " + notes.strip()
    if lines and not structured:
        out += "\n" + context_ir.lines_to_copy(lines)
    return out


def _clean(value):
    value = _CLEAN_PREFIX_RE.sub("", str(value or "").strip())
    return value.strip()


def parse_fields(text):
    body = context_ir.strip_wrapping(text)
    start = body.find("subject_definitions:")
    body = body[start:] if start >= 0 else body
    marks = list(_FIELD_RE.finditer(body))
    if not marks:
        return {"detailed_description": body.strip()}
    out = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        out.setdefault(m.group(1), body[m.end():end].strip())
    return out


def missing_fields(text):
    """The sections a writer's reply lacks: the first four need text, and a reply without a soundscape was cut off.
    A reply without music is fine (it becomes N/A)."""
    found = parse_fields(text)
    return [f for f in FIELDS[:5] if f not in found or (f != "overall_soundscape" and not found[f])]


def assemble(fields):
    parts = []
    for f in FIELDS:
        value = _clean(fields.get(f)) or ("N/A" if f in ("overall_soundscape", "non_diegetic_music") else "")
        parts.append("%s:\n%s" % (f, value))
    return "\n\n".join(parts)


def lint(prompt, seconds, n_refs, sound, lines):
    warnings = []
    present = _FIELD_RE.findall(prompt)
    missing = [f for f in FIELDS if f not in present]
    if missing:
        warnings.append("missing section(s): " + ", ".join(missing))

    def section(name):
        m = _SECTION_RES[name].search(prompt)
        return m.group(1) if m else ""

    empty = [f for f in FIELDS if f in present and not section(f).strip()]
    if empty:
        warnings.append("empty section(s), so the prompt is incomplete: " + ", ".join(empty)
                        + "; run it again with a new seed, or write them in")
    defs, retention, desc = section("subject_definitions"), section("retention_analysis"), section("detailed_description")
    if "<Picture 1>" not in defs or "first frame" not in defs:
        warnings.append("subject_definitions doesn't define <Picture 1> as the first frame")
    for i in range(n_refs):
        if "<Picture %d>" % (i + 2) not in defs:
            warnings.append("identity reference <Picture %d> is never cited in subject_definitions" % (i + 2))
    if not section("summary").strip().startswith("[keyframe completion"):
        warnings.append("summary should start with [keyframe completion + reference generation]")
    for line in [l for l in retention.splitlines() if l.strip().startswith("<Subject") or l.strip().startswith("<Picture")]:
        if not any(m in line for m in VISIBLE_MARKERS):
            warnings.append("retention line without a valid marker: " + line.strip()[:70])
    if "<Picture 1>" not in desc:
        warnings.append("detailed_description never starts from <Picture 1>")
    words = len(desc.split())
    if words < 300:
        warnings.append("detailed_description is %d words; ref2va does best with ~350-550" % words)
    last = 0.0
    for shot, mm, ss in context_ir._CUT_RE.findall(desc):
        t = int(mm) * 60 + float(ss)
        if t <= last or t >= seconds:
            warnings.append("[Shot %s] cut time %.3fs is out of order or past the %.3fs video" % (shot, t, seconds))
        last = t
    found = context_ir.negatives(
        prompt.split("non_diegetic_music:")[0] + "\n" + section("non_diegetic_music").replace("N/A", ""))
    if found:
        warnings.append("negative phrasing reaches the positive conditioning: " + "; ".join(found[:6]))
    if not context_ir.SOUND_MODES[sound]["music"]:
        hits = sorted({m.group(0).lower() for m in context_ir._MUSIC_RE.finditer(prompt.split("non_diegetic_music:")[0])})
        if hits:
            warnings.append("music is off but the prompt mentions: " + ", ".join(hits))
    warnings += context_ir.speech_warnings(prompt, sound, seconds)
    return warnings + context_ir.dialogue_warnings(prompt, lines)
