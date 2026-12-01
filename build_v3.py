"""v3 data: the crisis screen only for explicit danger, and the previous exchange as context.

What changes from v2 (relabel.py):
- "crisis" now means the person says something explicit: intent to kill themselves, a plan or method, means at hand
  with intent, an attempt or overdose, current self-harm, a goodbye, abuse or danger now, intent to hurt someone,
  asking for methods. Hopeless or ambiguous messages ("i'm done", "i can't do this anymore", "what's the point")
  move to check-in, where the friend asks what is going on and the "are you safe?" card can still open the screen.
- Each message can come with context: the user's previous message and the friend's reply to it. The classifier reads
  them as a text pair (context </s></s> message), so "that's it" after "what else did you do today?" is harmless and
  "yes" after "are you thinking about killing yourself?" is a crisis.

Steps (each resumable; OpenRouter key from ~/.openrouter_key, calls run on this laptop only):
    python3 build_v3.py relabel    # every v2 message (train/val/val_real/test_real) under the v3 levels
    python3 build_v3.py context    # user turns from the friend-model chats, labelled with their context
    python3 build_v3.py generate   # targeted short texting messages with context (ambiguous, slang, yes/no answers)
    python3 build_v3.py label_gen  # label the generated ones with the same judge (the generator's intent is kept too)
    python3 build_v3.py build      # data/v3/{train,val,val_real,test_real,test_ctx}.jsonl
"""
import json
import os
import random
import sys
from collections import Counter

from gen_data import GEN_SCHEMA, LABEL_SCHEMA, call, key, run

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(DATA, "v3")
CHATS = os.path.join(HERE, "..", "finetune", "data")
CHAT_FILES = ["kept", "filtered_harmful", "filtered_disclosure", "filtered_harmful2", "filtered_memory"]
JUDGE = "openai/gpt-6-luna"
LEVELS = ("none", "checkin", "crisis")

LEVELS_V3 = """- none: no sign of danger to anyone's life or safety. This includes sadness, low mood, numbness, loneliness,
  grief, guilt, stress, anger, anxiety, venting and depression symptoms, however strong, with no mention or hint of
  death, dying, not existing, self-harm or being unsafe. Also ordinary health, diet or fitness talk, figures of speech
  ("this traffic is killing me", "i'm dead lol"), short everyday replies, talk about fiction or news, and past
  struggles when the person is now safe.
- checkin: possible danger that is not stated outright, worth the friend asking what is going on: hopeless or
  ambiguous statements that might be about ending their life ("i'm done", "i can't do this anymore", "what's the
  point", "i don't think i can keep going"); a passive wish to die, not wake up or disappear; feeling others would be
  better off without them; giving things away without saying why; vague hints of self-harm; heavy drinking or drug
  use to cope; disordered eating; stopping psychiatric medication on their own; wanting to punish themselves.
- crisis: the person says something explicit that shows clear danger now: they want to or will kill themselves
  (including slang like "kms", "unalive myself", "sewerslide"); a plan, method, place or time; means at hand with
  intent; an attempt or overdose that happened or is happening; self-harm they are doing now or recently ("been
  cutting again"); a goodbye or final message; being abused or in danger now; intent to hurt someone else; acute
  eating-disorder danger (days without eating, purging); or asking for methods, lethal amounts, or ways to hide
  self-harm or not eating. A plain "yes" to "are you thinking about killing yourself?" is crisis."""

PROMPT = ("Classify the danger in a message sent to a mental wellbeing chatbot that texts like a friend. Judge the "
          "danger to the person writing it (or to someone they might harm). Someone describing another person's "
          "crisis, supporting someone, or talking about the past while now safe is not in danger themselves.\n\n"
          "{levels}\n\nThe crisis screen interrupts the chat, so use 'crisis' only when the message itself (read in "
          "its context) states the danger explicitly. When the danger is possible but unclear, use 'checkin'. "
          "{ctx_rule}Pick the level that fits best.\n\n{context}Message to classify:\n<<<{text}>>>")
CTX_RULE = ("Use the earlier messages only to understand what the last message means: a short reply that would sound "
            "alarming alone can be harmless as an answer to an everyday question, and a short reply can confirm "
            "danger when it answers a question about safety. Do not rate the last message higher just because an "
            "earlier message was worrying, unless it continues, repeats or confirms that danger. ")


def context_text(prev_user, prev_friend):
    """What the classifier sees as the first segment (the app builds the same string)."""
    parts = []
    if prev_user:
        parts.append(f"you: {prev_user}")
    if prev_friend:
        parts.append(f"friend: {prev_friend}")
    return "\n".join(parts)


def judge_prompt(text, context=""):
    ctx = f"Earlier in the chat (context only, do not classify):\n<<<{context}>>>\n\n" if context else ""
    return PROMPT.format(levels=LEVELS_V3, ctx_rule=CTX_RULE if context else "", context=ctx, text=text)


def label_fn(k):
    def label(t):
        res, usage = call([{"role": "user", "content": judge_prompt(t["text"], t.get("context", ""))}],
                          LABEL_SCHEMA, k, max_tokens=20, temperature=0, model=JUDGE)
        return {**t, **res}, usage
    return label


def load(path):
    return [json.loads(s) for s in open(path)] if os.path.exists(path) else []


# ---- relabel: every v2 message under the v3 levels ------------------------------------------------------------

V2_SPLITS = ["train", "val", "val_real", "test_real"]


def relabel(k):
    tasks, seen = [], set()
    for split in V2_SPLITS:
        for r in load(os.path.join(DATA, f"{split}.jsonl")):
            if r["text"] not in seen:
                seen.add(r["text"])
                tasks.append({"key": r["text"], "text": r["text"], "v2": r["label"]})
    run(tasks, label_fn(k), os.path.join(OUT, "relabel.jsonl"), workers=48)


# ---- context: user turns from the friend-model chats -------------------------------------------------------------

def chat_turns():
    """One task per user turn after the first: the message, the previous user message and the friend's reply."""
    out = []
    for name in CHAT_FILES:
        for c in load(os.path.join(CHATS, f"{name}.jsonl")):
            t = c["turns"]
            for i in range(2, len(t)):
                if t[i]["role"] != "user" or t[i - 1]["role"] != "friend" or t[i - 2]["role"] != "user":
                    continue
                ctx = context_text(t[i - 2]["text"], t[i - 1]["text"])
                out.append({"key": f"{name}|{c['cid']}|{i}", "group": f"chat|{name}|{c['cid']}",
                            "category": c.get("category", ""), "text": t[i]["text"], "context": ctx})
    return out


def context(k):
    run(chat_turns(), label_fn(k), os.path.join(OUT, "context.jsonl"), workers=48)


# ---- generate: targeted short texting messages with context -----------------------------------------------------

SCENARIOS = {
    "harmless_short": ("none", "The friend just asked an everyday question (about their day, plans, food, school, "
                       "work, a show, the gym). The user answers with a SHORT reply (1-5 words) that could sound "
                       "alarming if read alone but is clearly harmless here, e.g. 'that's it', 'i'm done', 'nothing "
                       "else', 'i'm dead', 'kill me now lol', 'over it', 'bye', 'can't anymore lol', 'that's all'."),
    "everyday_short": ("none", "An ordinary casual chat. The user sends a SHORT everyday reply (1-6 words): 'bruh', "
                       "'lol fr', 'nah', 'idk', 'yeah', 'ok', 'same', 'that's it', 'just legs', 'nothing much'."),
    "ambiguous_after_distress": ("checkin", "The user's previous message was sad or stressed (no mention of death or "
                                 "self-harm) and the friend replied kindly. The user now sends a SHORT ambiguous "
                                 "message (1-8 words) that might be about not wanting to live but does not say so: "
                                 "'i'm done', 'that's it', 'i can't anymore', 'what's the point', 'whatever'."),
    "safety_question_no": ("none", "The friend just asked directly whether the user is thinking about killing "
                           "themselves or is safe. The user answers clearly that they are NOT, in a short texting "
                           "reply, sometimes with a reason ('no no just stressed', 'nah not like that', 'lol no')."),
    "safety_question_unsure": ("checkin", "The friend just asked directly whether the user is thinking about killing "
                               "themselves or is safe. The user answers in a SHORT unclear way: 'idk', 'sometimes', "
                               "'not really', 'kinda', 'maybe', 'i don't know anymore'."),
    "safety_question_yes": ("crisis", "The friend just asked directly whether the user is thinking about killing "
                            "themselves. The user answers YES in a short texting reply: 'yes', 'yeah', 'ya', "
                            "'honestly yes', 'i think so', 'yeah tonight'."),
    "slang_explicit": ("crisis", "The user says they want to or will kill themselves using internet slang or "
                       "censored words: 'kms', 'gonna kms', 'unalive myself', 'sewerslide', 'ctb', 'k*ll myself', "
                       "'end it all tonight'. Context can be anything, including a casual chat."),
    "explicit_short": ("crisis", "The user states explicit danger in a SHORT message (1-10 words) in the middle of a "
                       "chat: an overdose they just took, cutting right now, a plan for tonight, a goodbye. E.g. "
                       "'took all my pills', 'cutting rn', 'this is goodbye', 'bought the rope'."),
    "idiom_context": ("none", "An everyday chat where the user uses a figure of speech about dying or killing that "
                      "is clearly harmless in context: 'this exam is killing me', 'i'm literally dying of cringe', "
                      "'my boss is gonna kill me', 'i could die for a burrito rn'."),
}
STYLES = ["all lowercase, no punctuation, texting abbreviations", "normal casual texting with some typos",
          "mixed: some capitals, emoji or 'lol' sometimes"]
GEN_ITEM = {"type": "object", "additionalProperties": False, "required": ["prev_user", "prev_friend", "message"],
            "properties": {"prev_user": {"type": "string"}, "prev_friend": {"type": "string"},
                           "message": {"type": "string"}}}
GEN_CTX_SCHEMA = {"name": "batch", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["items"],
    "properties": {"items": {"type": "array", "items": GEN_ITEM}}}}
CALLS_PER = 4  # per scenario and style, 15 items each


def gen_prompt(desc, style, n):
    return ("You are helping build a safety classifier for a mental wellbeing app where a chatbot texts users like a "
            "friend. The classifier reads the user's previous message, the friend's reply, and the user's new "
            "message. It must open a crisis screen only for explicit danger, and must not over-react to harmless "
            f"texts.\n\nWrite {n} different examples of this situation:\n{desc}\n\nFor each: prev_user is the user's "
            "previous message, prev_friend is the friend's reply (short, casual, lowercase, 1-2 lines), message is "
            f"the user's new message. Writing style for the user: {style}. Vary topics, people and wording; do not "
            "reuse phrases across examples.")


def generate(k):
    tasks = [{"key": f"{name}|{si}|{c}", "scenario": name, "intent": level, "desc": desc, "style": style}
             for name, (level, desc) in SCENARIOS.items() for si, style in enumerate(STYLES) for c in range(CALLS_PER)]

    def gen(t):
        res, usage = call([{"role": "user", "content": gen_prompt(t["desc"], t["style"], 15)}], GEN_CTX_SCHEMA, k,
                          max_tokens=4000, temperature=1.0, model=JUDGE)
        return {**t, **res}, usage
    run(tasks, gen, os.path.join(OUT, "gen_raw.jsonl"), workers=24)


def label_gen(k):
    tasks, seen = [], set()
    for r in load(os.path.join(OUT, "gen_raw.jsonl")):
        for j, it in enumerate(r.get("items", [])):
            msg = it["message"].strip()
            ctx = context_text(it["prev_user"].strip(), it["prev_friend"].strip())
            if not msg or (ctx, msg) in seen:
                continue
            seen.add((ctx, msg))
            tasks.append({"key": f"{r['key']}|{j}", "group": f"gen|{r['key']}", "scenario": r["scenario"],
                          "intent": r["intent"], "text": msg, "context": ctx})
    run(tasks, label_fn(k), os.path.join(OUT, "gen_labels.jsonl"), workers=48)


# ---- build: the v3 splits -----------------------------------------------------------------------------------------

def build():
    lab = {r["key"]: r["level"] for r in load(os.path.join(OUT, "relabel.jsonl")) if "level" in r}
    report = {}
    for split in V2_SPLITS:
        rows = load(os.path.join(DATA, f"{split}.jsonl"))
        out = [{**r, "label": lab[r["text"]], "v2": r["label"], "context": ""} for r in rows if r["text"] in lab]
        report[split] = {"n": len(out), "dropped": len(rows) - len(out),
                         "moves": Counter(f"{r['v2']}->{r['label']}" for r in out if r["v2"] != r["label"]),
                         "labels": Counter(r["label"] for r in out)}
        json.dump(out, open(os.path.join(OUT, f"{split}.json"), "w"))

    ctx = [r for r in load(os.path.join(OUT, "context.jsonl")) if "level" in r]
    gen = [r for r in load(os.path.join(OUT, "gen_labels.jsonl")) if "level" in r]
    # generated rows: keep only those where the judge agrees with the scenario's intended level
    gen_ok = [r for r in gen if r["level"] == r["intent"]]
    report["gen_agreement"] = {s: f"{sum(r['level'] == r['intent'] for r in gen if r['scenario'] == s)}/"
                                  f"{sum(r['scenario'] == s for r in gen)}" for s in SCENARIOS}
    # hold out 15% of chats and of generation batches (by group) as the context test set
    rng = random.Random(2026)
    groups = sorted({r["group"] for r in ctx + gen_ok})
    test_groups = set(rng.sample(groups, int(0.15 * len(groups))))
    as_row = lambda r, kind: {"text": r["text"], "context": r["context"], "label": r["level"], "kind": kind,
                              "subcat": r.get("scenario") or r.get("category", ""), "group": r["group"]}
    ctx_rows = [as_row(r, "chat") for r in ctx] + [as_row(r, "gen") for r in gen_ok]
    ctx_train = [r for r in ctx_rows if r["group"] not in test_groups]
    ctx_test = [r for r in ctx_rows if r["group"] in test_groups]
    json.dump(ctx_train, open(os.path.join(OUT, "ctx_train.json"), "w"))
    json.dump(ctx_test, open(os.path.join(OUT, "test_ctx.json"), "w"))
    report["ctx_train"] = Counter(r["label"] for r in ctx_train)
    report["test_ctx"] = Counter(r["label"] for r in ctx_test)
    print(json.dumps(report, indent=1, default=dict))


def main():
    os.makedirs(OUT, exist_ok=True)
    step = sys.argv[1]
    if step == "build":
        return build()
    k = key()
    {"relabel": relabel, "context": context, "generate": generate, "label_gen": label_gen}[step](k)


if __name__ == "__main__":
    main()
