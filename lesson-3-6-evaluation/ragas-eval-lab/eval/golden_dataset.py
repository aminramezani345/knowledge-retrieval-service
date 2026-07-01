"""Golden Q&A pairs for evaluation.

NOTE: an explicit list was not provided in the lesson prompt, so these 5 pairs
were authored directly from sample_docs/clinical_guidelines.txt (every reference
answer is stated verbatim in that document).
"""

GOLDEN = [
    {
        "question": "What medications reduce mortality in heart failure with reduced ejection fraction?",
        "reference": (
            "ACE inhibitors or ARBs, beta-blockers (carvedilol, metoprolol succinate, "
            "bisoprolol), and mineralocorticoid receptor antagonists (spironolactone, "
            "eplerenone) reduce mortality in HFrEF."
        ),
    },
    {
        "question": "When should an ICD be implanted in heart failure patients?",
        "reference": (
            "An ICD is recommended for patients with EF < 35% who remain on optimal "
            "medical therapy for at least 3 months."
        ),
    },
    {
        "question": "How often should heart failure patients be monitored?",
        "reference": "Heart failure patients should be monitored every 3 to 6 months.",
    },
    {
        "question": "What is the role of SGLT2 inhibitors in heart failure?",
        "reference": (
            "SGLT2 inhibitors (dapagliflozin, empagliflozin) are recommended for all "
            "HFrEF patients regardless of diabetes status and reduce hospitalisation by 25%."
        ),
    },
    {
        "question": "What BNP level strongly suggests heart failure?",
        "reference": "A BNP or NT-proBNP level above 400 pg/mL strongly suggests heart failure.",
    },
]
