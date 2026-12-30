"""The findings under study. Every other module takes its names from here."""

# Class name in the VinDr-CXR / VinBigData labels -> phrase used to ask a model about it.
PHRASES = {
    "Cardiomegaly": "Cardiomegaly.",
    "Pleural effusion": "Pleural effusion.",
    "Consolidation": "Consolidation.",
    "Atelectasis": "Atelectasis.",
    "Lung Opacity": "Lung opacity.",
    "Nodule/Mass": "Lung nodule or mass.",
    "Pleural thickening": "Pleural thickening.",
}
FINDINGS = tuple(PHRASES)
NO_FINDING = "No finding"

# "Opacity" is a broad word: a report may use it for a consolidation. The lenient verdict
# accepts any of these labels as support for a "Lung Opacity" claim.
LENIENT_SUPPORT = {
    "Lung Opacity": ("Lung Opacity", "Consolidation", "Infiltration", "Atelectasis", "Nodule/Mass"),
}
