# Note: Portions of this knowledge-base module were drafted with AI assistance
# in accordance with module assessment guidelines for documenting AI tool usage.

import numpy as np
import pandas as pd

from .paths import DATA_DIR


def get_knowledge_base():
    """Returns the two-layer rule base as a list of simple Python dictionaries."""
    rules = [
        # =====================================================================
        # LAYER 1: Intermediate Socioeconomic Fact Extraction (CF = 1.0)
        # =====================================================================
        {
            "id": "L1_EDU_ADV",
            "layer": 1,
            "conditions": {"education": ["Masters", "Prof-school", "Doctorate"]},
            "conclusion_attr": "AcademicTier",
            "conclusion_val": "Advanced",
            "cf": 1.0,
        },
        {
            "id": "L1_EDU_HIGH",
            "layer": 1,
            "conditions": {
                "education": ["Bachelors", "Some-college", "Assoc-acdm", "Assoc-voc"]
            },
            "conclusion_attr": "AcademicTier",
            "conclusion_val": "HigherEd",
            "cf": 1.0,
        },
        {
            "id": "L1_EDU_SEC",
            "layer": 1,
            "conditions": {
                "education": [
                    "Preschool", "1st-4th", "5th-6th", "7th-8th",
                    "9th", "10th", "11th", "12th", "HS-grad"
                ]
            },
            "conclusion_attr": "AcademicTier",
            "conclusion_val": "SecondaryOrLower",
            "cf": 1.0,
        },
        {
            "id": "L1_MAR_DUAL",
            "layer": 1,
            "conditions": {
                "marital.status": ["Married-civ-spouse", "Married-AF-spouse"]
            },
            "conclusion_attr": "HouseholdProfile",
            "conclusion_val": "DualSpouse",
            "cf": 1.0,
        },
        {
            "id": "L1_MAR_SINGLE",
            "layer": 1,
            "conditions": {
                "marital.status": [
                    "Divorced", "Separated", "Never-married",
                    "Widowed", "Married-spouse-absent"
                ]
            },
            "conclusion_attr": "HouseholdProfile",
            "conclusion_val": "SingleHead",
            "cf": 1.0,
        },
        {
            "id": "L1_ORG_US",
            "layer": 1,
            "conditions": {"native.country": ["United-States"]},
            "conclusion_attr": "OriginStatus",
            "conclusion_val": "US_Native",
            "cf": 1.0,
        },
        {
            "id": "L1_ORG_UNK",
            "layer": 1,
            "conditions": {"native.country": ["Unknown"]},
            "conclusion_attr": "OriginStatus",
            "conclusion_val": "Unknown",
            "cf": 1.0,
        },
        {
            "id": "L1_ORG_FOR",
            "layer": 1,
            "conditions": {"native.country": ["NOT_US_OR_UNKNOWN"]},
            "conclusion_attr": "OriginStatus",
            "conclusion_val": "ForeignBorn",
            "cf": 1.0,
        },

        # =====================================================================
        # LAYER 2: Goal Classification Rules (income = '>50K' or '<=50K')
        # =====================================================================
        # --- High-Income (>50K) Rules ---
        {
            "id": "L2_HIGH_1",
            "layer": 2,
            "conditions": {
                "HouseholdProfile": ["DualSpouse"],
                "WorkHours": ["Overtime"],
                "CapitalStatus": ["HighGain"],
            },
            "conclusion_attr": "income",
            "conclusion_val": ">50K",
            "cf": 0.92,
        },
        {
            "id": "L2_HIGH_2",
            "layer": 2,
            "conditions": {
                "CapitalStatus": ["HighGain"],
                "AgeGroup": ["PrimeWorking", "Senior"],
            },
            "conclusion_attr": "income",
            "conclusion_val": ">50K",
            "cf": 0.88,
        },
        {
            "id": "L2_HIGH_3",
            "layer": 2,
            "conditions": {
                "AcademicTier": ["Advanced"],
                "HouseholdProfile": ["DualSpouse"],
            },
            "conclusion_attr": "income",
            "conclusion_val": ">50K",
            "cf": 0.85,
        },
        {
            "id": "L2_HIGH_4",
            "layer": 2,
            "conditions": {
                "OriginStatus": ["US_Native"],
                "AcademicTier": ["Advanced"],
                "WorkHours": ["Overtime"],
            },
            "conclusion_attr": "income",
            "conclusion_val": ">50K",
            "cf": 0.78,
        },
        {
            "id": "L2_HIGH_5",
            "layer": 2,
            "conditions": {
                "AcademicTier": ["HigherEd"],
                "HouseholdProfile": ["DualSpouse"],
                "occupation": ["Exec-managerial", "Prof-specialty", "Tech-support"],
                "AgeGroup": ["PrimeWorking"],
            },
            "conclusion_attr": "income",
            "conclusion_val": ">50K",
            "cf": 0.72,
        },

        # --- Lower/Moderate-Income (<=50K) Rules ---
        {
            "id": "L2_LOW_1",
            "layer": 2,
            "conditions": {
                "AcademicTier": ["SecondaryOrLower"],
                "HouseholdProfile": ["SingleHead"],
                "CapitalStatus": ["None"],
            },
            "conclusion_attr": "income",
            "conclusion_val": "<=50K",
            "cf": 0.90,
        },
        {
            "id": "L2_LOW_2",
            "layer": 2,
            "conditions": {
                "AgeGroup": ["Young"],
                "CapitalStatus": ["None"],
            },
            "conclusion_attr": "income",
            "conclusion_val": "<=50K",
            "cf": 0.88,
        },
        {
            "id": "L2_LOW_3",
            "layer": 2,
            "conditions": {
                "WorkHours": ["PartTime"],
                "CapitalStatus": ["None"],
            },
            "conclusion_attr": "income",
            "conclusion_val": "<=50K",
            "cf": 0.85,
        },
        {
            "id": "L2_LOW_4",
            "layer": 2,
            "conditions": {
                "HouseholdProfile": ["SingleHead"],
                "CapitalStatus": ["None"],
                "occupation": [
                    "Other-service", "Handlers-cleaners", "Farming-fishing",
                    "Machine-op-inspct", "Adm-clerical", "Unknown"
                ],
            },
            "conclusion_attr": "income",
            "conclusion_val": "<=50K",
            "cf": 0.82,
        },
        {
            "id": "L2_LOW_5",
            "layer": 2,
            "conditions": {
                "AcademicTier": ["SecondaryOrLower"],
                "CapitalStatus": ["None"],
                "WorkHours": ["FullTime"],
            },
            "conclusion_attr": "income",
            "conclusion_val": "<=50K",
            "cf": 0.76,
        },
    ]
    return rules


def check_rule_match(rule, working_memory):
    """Checks if all conditions in a rule dictionary are satisfied by working_memory."""
    for column, allowed_values in rule["conditions"].items():
        if column not in working_memory:
            return False

        fact_value = working_memory[column]
        if allowed_values == ["NOT_US_OR_UNKNOWN"]:
            if fact_value in ["United-States", "Unknown"]:
                return False
        elif fact_value not in allowed_values:
            return False

    return True


def run_two_hop_demo(train_df, rules):
    """Runs a multi-hop check across adult_train.csv using pandas and numpy."""
    # Step 1: Apply Layer 1 rules to create intermediate columns in a copy of train_df
    df = train_df.copy()
    for attr in ["AcademicTier", "HouseholdProfile", "OriginStatus"]:
        df[attr] = "Unassigned"

    for index, row in df.iterrows():
        wm = row.to_dict()
        for rule in rules:
            if rule["layer"] == 1 and check_rule_match(rule, wm):
                df.at[index, rule["conclusion_attr"]] = rule["conclusion_val"]

    # Step 2: Check Layer 2 rule precision on the training set using NumPy
    print("\nLayer 2 Rule Verification on adult_train.csv:")
    for rule in rules:
        if rule["layer"] == 2:
            matches = []
            for _, row in df.iterrows():
                matches.append(check_rule_match(rule, row.to_dict()))
            matches = np.array(matches)

            matched_count = np.sum(matches)
            if matched_count > 0:
                actual_labels = df.loc[matches, "income"].to_numpy()
                empirical_acc = np.mean(actual_labels == rule["conclusion_val"])
                print(
                    f"  {rule['id']} (specificity={len(rule['conditions'])}, CF={rule['cf']:.2f}): "
                    f"matched {matched_count:,} rows | train precision = {empirical_acc:.2%}"
                )


if __name__ == "__main__":
    kb = get_knowledge_base()
    print(f"Loaded {len(kb)} rules successfully.")

    train_data = pd.read_csv(DATA_DIR / "adult_train.csv", keep_default_na=False)
    run_two_hop_demo(train_data, kb)