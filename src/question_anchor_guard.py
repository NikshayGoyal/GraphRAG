"""Conservative application-only gate for missing explicit question references.

This checks lexical coverage, not entity resolution or semantic entailment.
Limit it to nested questions; recognize multiword title-cased names and quoted
phrases. No additional provider call, no inference, no change to frozen evaluator.
It can over-abstain on aliases or unusually capitalized natural language.
"""
import re
from .chain_answers import requires_chain,phrase_in

_TITLE=r"[A-Z][a-zA-Z0-9]*(?:[-’'][A-Za-z0-9]+)*"
_CONNECT=r"(?:of|the|and|or|with|for|in|on|to|by|at|from|de|van|von)"
_NAMES=re.compile(r"\b"+_TITLE+r"(?:\s+(?:"+_CONNECT+r"\s+)*"+_TITLE+r")+\b")
_QUOTES=re.compile(r'"([^"\n]{2,100})"|“([^”\n]{2,100})”')
_INITIAL=re.compile(r"^\s*(?:What|Which|Who|Where|When|Why|How|Tell|Explain)\b\s*",re.I)
VERSION="explicit-anchor-gate-v1"

def explicit_anchors(question):
    if not requires_chain(question):return []
    anchors=[m.group(1) or m.group(2) for m in _QUOTES.finditer(question)]
    anchors.extend(m.group() for m in _NAMES.finditer(_INITIAL.sub("",question)))
    return list(dict.fromkeys(anchors))

def missing_anchors(question,claims):
    # Each required named reference must be present in at least one retained
    # claim and its own cited text, not merely an unused retrieved passage.
    return [anchor for anchor in explicit_anchors(question) if not any(
        phrase_in(anchor,c["text"]) and any(
            phrase_in(anchor,q["text"]) for q in c["quotes"]) for c in claims)]
