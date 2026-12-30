import pytest

from boxtrust.claims.rules import NEGATIVE as N
from boxtrust.claims.rules import POSITIVE as P
from boxtrust.claims.rules import UNCERTAIN as U
from boxtrust.claims.rules import label_sentence


@pytest.mark.parametrize("sentence,expected", [
    ("There is a large right pleural effusion.", {"Pleural effusion": P}),
    ("No pneumothorax is identified.", {}),
    ("There is no focal consolidation, pleural effusion, or pneumothorax.",
     {"Consolidation": N, "Pleural effusion": N}),
    ("Small left pleural effusion with adjacent atelectasis.", {"Pleural effusion": P, "Atelectasis": P}),
    ("Left basilar opacity may represent atelectasis or consolidation.",
     {"Lung Opacity": P, "Atelectasis": U, "Consolidation": U}),
    ("No pleural effusion, but there is bibasilar atelectasis.", {"Pleural effusion": N, "Atelectasis": P}),
    ("The heart is mildly enlarged.", {"Cardiomegaly": P}),
    ("The cardiac silhouette is enlarged.", {"Cardiomegaly": P}),
    ("Moderate cardiomegaly.", {"Cardiomegaly": P}),
    ("There is no cardiomegaly.", {"Cardiomegaly": N}),
    ("The heart is not enlarged.", {"Cardiomegaly": N}),
    ("The heart size is normal.", {"Cardiomegaly": N}),
    ("Heart size is top normal.", {"Cardiomegaly": U}),
    ("Heart size is borderline enlarged.", {"Cardiomegaly": U}),
    ("The cardiomediastinal silhouette is within normal limits.", {}),
    ("A small effusion cannot be excluded.", {"Pleural effusion": U}),
    ("Pericardial effusion.", {}),
    ("The right pleural effusion has resolved.", {"Pleural effusion": N}),
    ("No significant change in the left pleural effusion.", {"Pleural effusion": P}),
    ("There is a 2 cm nodule in the right upper lobe.", {"Nodule/Mass": P}),
    ("No suspicious nodules or masses.", {"Nodule/Mass": N}),
    ("Biapical pleural thickening.", {"Pleural thickening": P}),
    ("The lungs are clear without focal opacity.", {"Lung Opacity": N}),
    ("Right lower lobe infiltrate.", {"Lung Opacity": P}),
    ("The lungs are clear.", {}),
])
def test_label_sentence(sentence, expected):
    assert label_sentence(sentence) == expected
