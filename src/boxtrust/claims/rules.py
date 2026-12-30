"""Rule-based sentence labels: which findings does a sentence assert, deny or leave open?

PILOT ONLY. The rules are transparent and their decisions are exported for manual checking.
The main study should use CheXbert behind the same function signature (SentenceLabeller).
"""
import re
from collections.abc import Callable

POSITIVE, UNCERTAIN, NEGATIVE = "positive", "uncertain", "negative"
SentenceLabeller = Callable[[str], dict[str, str]]

_MENTIONS = {finding: re.compile(pattern, re.I) for finding, pattern in {
    "Cardiomegaly": r"cardiomegaly|(?:heart|cardiac(?: silhouette| size| shadow| contour)?)\b[^.;,]*?\benlarged"
                    r"|enlarge(?:d|ment)(?: of)?(?: the)? (?:heart|cardiac)"
                    r"|(?:heart|cardiac)(?: silhouette)?(?: size)?[^.;,]*?\b(?:normal|unremarkable|borderline)",
    "Pleural effusion": r"(?<!pericardial )effusions?|pleural fluid|hydrothorax",
    "Consolidation": r"consolidat\w*",
    "Atelectasis": r"atelecta\w*|(?:lung|lobar|lobe) collapse|collapse of the[\w ]*(?:lung|lobe)",
    "Lung Opacity": r"opacit\w*|opacif\w*|infiltrat\w*|air ?-?space disease",
    "Nodule/Mass": r"nodul\w*|\bmass(?:es)?\b(?! effect)",
    "Pleural thickening": r"pleural(?: and parenchymal| apical)? (?:thickening|scarring)"
                          r"|thickening of the pleura",
}.items()}
_CLAUSE_BREAK = re.compile(r"[.;]|\bbut\b|\bhowever\b|\balthough\b|\bthough\b|, with\b", re.I)
_DENIED_BEFORE = re.compile(
    r"\bno\b(?! (?:significant |interval )*change)|\bwithout\b|\bnegative for\b|\bfree of\b"
    r"|\bclear of\b|\babsence of\b|\bnot (?:have|show|demonstrate)\b", re.I)
_DENIED_AFTER = re.compile(
    r"\b(?:is|are|was|were|has|have)(?: been)? (?:not (?!excluded|entirely)|absent|resolved|cleared"
    r"|excluded|ruled out)|\bnot (?:seen|identified|present|visuali[sz]ed|enlarged)", re.I)
_UNSURE_BEFORE = re.compile(
    r"\bmay\b|\bmight\b|\bcould\b|\bpossibl[ey]\b|\bquestionable\b|\bsuspicious for\b"
    r"|\bcannot (?:exclude|rule out)\b|\bversus\b|\bvs\b", re.I)
_UNSURE_AFTER = re.compile(
    r"\b(?:cannot|can not|not)(?: be)?(?: entirely)? (?:excluded|ruled out)|\bis possible\b"
    r"|\bare possible\b|\bis suspected\b", re.I)
_NORMAL_HEART = re.compile(r"normal|unremarkable|borderline", re.I)
_BORDERLINE_HEART = re.compile(r"borderline|top.?normal|upper limits? of normal", re.I)
_NOT = re.compile(r"\bnot\b", re.I)
_STRENGTH = {POSITIVE: 3, UNCERTAIN: 2, NEGATIVE: 1}


def label_sentence(sentence: str) -> dict[str, str]:
    """{finding: positive | uncertain | negative} for each finding the sentence mentions.

    If a finding is mentioned more than once, the strongest statement counts.
    """
    labels: dict[str, str] = {}
    for clause in _CLAUSE_BREAK.split(sentence):
        for finding, pattern in _MENTIONS.items():
            for mention in pattern.finditer(clause):
                label = _label_mention(finding, clause, mention)
                if _STRENGTH[label] > _STRENGTH.get(labels.get(finding), 0):
                    labels[finding] = label
    return labels


def _label_mention(finding, clause, mention) -> str:
    before, words, after = clause[:mention.start()], mention.group(), clause[mention.end():]
    if finding == "Cardiomegaly" and _NORMAL_HEART.search(words):
        return UNCERTAIN if _BORDERLINE_HEART.search(clause[mention.start():]) else NEGATIVE
    if _UNSURE_AFTER.search(after):
        return UNCERTAIN
    if _DENIED_BEFORE.search(before) or _DENIED_AFTER.search(after) or _NOT.search(words):
        return NEGATIVE
    return UNCERTAIN if _UNSURE_BEFORE.search(before) else POSITIVE
