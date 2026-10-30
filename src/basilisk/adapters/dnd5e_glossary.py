"""Small SRD terminology seed. RU/UK labels are search aliases, not official
translations. This is vocabulary, not an edition-dependent rules engine.
"""

from basilisk.glossary import Glossary, GlossaryTerm

SOURCE = "SRD 5.1, Wizards of the Coast, CC-BY-4.0"

GLOSSARY = Glossary("dnd5e-terms-1", (
    GlossaryTerm("fireball", {
        "en": ("Fireball",), "ru": ("Огненный шар",),
        "uk": ("Вогняна куля", "фаєрбол", "файрбол"),
    }, "Spell name; see the Fireball entry, not Fire Bolt.", SOURCE + ", Spells"),
    GlossaryTerm("delayed-blast-fireball", {
        "en": ("Delayed Blast Fireball",),
        "ru": ("Замедленный огненный шар",),
        "uk": ("Відкладена вогняна куля",),
    }, "A separate spell from Fireball; see Delayed Blast Fireball.",
        SOURCE + ", Spells"),
    GlossaryTerm("advantage", {
        "en": ("advantage",), "ru": ("преимущество", "преимуществом"),
        "uk": ("перевага", "перевагою"),
    }, "Roll terminology; see Advantage and Disadvantage.",
        SOURCE + ", Using Ability Scores"),
    GlossaryTerm("grapple", {
        "en": ("grapple", "grappling"), "ru": ("захват", "захвата"),
        "uk": ("захоплення",),
    }, "Combat terminology; see Grappling and the Grappled condition.",
        SOURCE + ", Combat"),
))
