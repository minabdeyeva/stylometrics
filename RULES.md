# Rule catalogue

Generated from the live registry (`python scripts/build_rule_docs.py`).
Thresholds are starting points, not calibrated probabilities.

| Rule ID | Trope | Threshold | Status | Description |
| --- | --- | ---: | --- | --- |
| `simile.like_np` | simile | 0.55 | default | NP comparison introduced by 'like' ('eyes like coals'). |
| `simile.as_as` | simile | 0.55 | default | The 'as ADJ as NOUN' comparison construction. |
| `simile.as_if` | simile | 0.55 | default | Hypothetical comparison with 'as if' / 'as though'. |
| `metaphor.copular` | metaphor | 0.55 | default | Copular predication across semantic domains ('heart was a stone'). |
| `metaphor.adjective_noun` | metaphor | 0.55 | default | A concrete/sensory adjective applied to an abstract noun. |
| `metaphor.physical_verb_abstract_object` | metaphor | 0.55 | default | A physical verb takes an abstract object ('swallowed his pride'). |
| `metaphor.source_of_target` | metaphor | 0.55 | default | A concrete source noun governs an abstract target ('sea of faces'). |
| `personification.human_verb` | personification | 0.60 | default | An inanimate subject governs a human-specific predicate. |
| `personification.human_adjective` | personification | 0.60 | default | A human trait or emotion is predicated of an inanimate noun. |
| `hyperbole.number` | hyperbole | 0.55 | default | Implausibly large number + time/quantity noun ('a million times'). |
| `hyperbole.embodied` | hyperbole | 0.55 | default | First-person bodily extreme ('I'm starving', 'I'm freezing'). |
| `hyperbole.intensifier_absolute` | hyperbole | 0.55 | default | Intensifier + absolute/extreme adjective ('totally unique'). |
| `hyperbole.extreme_lexeme` | hyperbole | 0.55 | experimental | An extreme adjective used of an abstract/emotive subject. |
| `hyperbole.absolute_quantifier` | hyperbole | 0.55 | experimental | Absolute quantifier in a personal, non-literal claim ('always'). |
| `hyperbole.idiom` | hyperbole | 0.55 | default | Conventional hyperbolic idiom ('to die for', 'scared to death'). |
| `oxymoron.amod` | oxymoron | 0.65 | default | Adjective + noun with contradictory meanings ('deafening silence'). |
| `oxymoron.adjective_pair` | oxymoron | 0.65 | default | Two linked adjectives with contradictory meanings ('bitter-sweet'). |
| `oxymoron.of_phrase` | oxymoron | 0.65 | default | 'NOUN of NOUN' contradiction ('the sound of silence'). |
| `oxymoron.lexicalised` | oxymoron | 0.65 | default | A lexicalised oxymoron such as 'bittersweet'. |
| `litotes.negated_negative` | litotes | 0.55 | default | Negation of a negative adjective/noun ('not bad'). |
| `metonymy.institution` | metonymy | 0.65 | default | Place/institution name stands for the people who act ('the White House said'). |
| `metonymy.substance` | metonymy | 0.65 | experimental | Container stands for its contents ('hit the bottle'). |
| `irony.evaluative_clash` | irony | 0.55 | experimental | A positive evaluative word collides with negative context. |

## Notes

* Experimental rules are only executed when `StylomizerConfig(include_experimental=True)` or the `--experimental` CLI flag is used.
* A rule proposes candidates; the engine applies thresholds, overlap resolution and per-sentence caps.
* See [STYLOMIZER.md](STYLOMIZER.md) for the operational definition behind each rule.
