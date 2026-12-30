"""Is a claim right, according to the three readers?"""
from collections.abc import Mapping

from boxtrust.findings import LENIENT_SUPPORT

TRUE, FALSE, DISPUTED = "true", "false", "disputed"


def judge(finding: str, image_votes: Mapping[str, int], lenient: bool = False) -> str:
    """true = at least two of three readers marked the finding, false = none, disputed = one.

    Only the finding counts, not where the box is. Location is scored separately. "true" means
    that the readers agreed, not that the diagnosis was proven.
    """
    accepted = LENIENT_SUPPORT.get(finding, (finding,)) if lenient else (finding,)
    votes = max(int(image_votes.get(name, 0)) for name in accepted)
    return TRUE if votes >= 2 else DISPUTED if votes == 1 else FALSE
