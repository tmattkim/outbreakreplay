"""Shared surface lexicon: symptom phrases used by the renderer.

The scripted agents get a *separate*, broader keyword list (agents/extract.py) so they do not simply
invert the renderer's phrase table.
"""

# Symptom phrases per syndrome. The renderer draws one at random each time it mentions a syndrome, so the wording
# varies between documents. validate.py also accepts these phrases as symptom terms.
SYMPTOMS = {
    "gastrointestinal": [
        "vomiting and diarrhea", "a stomach bug", "stomach illness", "gastroenteritis", "nausea and vomiting",
        "a nasty stomach virus", "diarrheal illness", "stomach cramps and vomiting",
    ],
    "respiratory": [
        "fever and cough", "a respiratory illness", "flu-like symptoms", "a bad cough and fever", "chest infections",
        "influenza-like illness", "a hacking cough and high fever", "breathing trouble and fever",
    ],
    "rash_fever": [
        "a fever and rash", "a spotty rash with fever", "a rash illness", "blistering rashes", "fevers and red rashes",
        "a rash and high temperature", "itchy rashes and fever",
    ],
}

# Formal syndrome names, used in health office bulletins and headlines ("Investigation of respiratory illness at ...").
SYNDROME_LABEL = {"gastrointestinal": "gastrointestinal illness", "respiratory": "respiratory illness",
                  "rash_fever": "fever-and-rash illness"}

# Everyday syndrome words for headlines ("flu season arrives"). The scripted agents also use them in search queries
# (agents/base.py).
SEASON_WORD = {"gastrointestinal": "stomach bug", "respiratory": "flu", "rash_fever": "rash"}

# Month names for the paper's correction and the setting's notice that date a misdated cluster; index = month - 1.
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
