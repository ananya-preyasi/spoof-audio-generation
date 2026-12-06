"""The 15 test sentences used in the experiment.

They vary in length, vocabulary and punctuation (a date, a proper name,
technical terms) so the evaluation is not based on one easy sentence. None of
them were spoken in the reference recording, so every output is unseen text.
"""

DEFAULT_SENTENCES = [
    "Kindly download and execute the attached python file before coming to class tomorrow.",
    "I am not feeling well enough to attend today's lecture.",
    "Decision making in the field of public policy involves high stakes, in both money and lives.",
    "Variables in the real world are rarely all directly dependent on each other.",
    "I need to complete my coding assignment by April 12th.",
    "Generative adversarial networks consist of a generator and a discriminator.",
    "My name is Ananya Preyasi.",
    "Speech synthesis technology raises important ethical questions.",
    "An adversarial perturbation is a carefully crafted, imperceptible change to an input.",
    "The model has never heard me say this sentence before.",
    "Spoofed audio can be used maliciously to impersonate real people.",
    "Optimization is the act of obtaining the best result under any circumstances.",
    "Modern text to speech systems sound increasingly natural and human like.",
    "I recorded a short voice sample and the model cloned my voice from it.",
    "This is the final generated sample demonstrating voice cloning capabilities.",
]


def load_sentences(path: str | None) -> list[str]:
    """Read one sentence per line from a text file, or return the defaults."""
    if not path:
        return list(DEFAULT_SENTENCES)
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]
