import unittest

from adult_income.evaluation import evaluate_test_data
from adult_income.paths import DATA_DIR
from adult_income.preprocessing import (
    discretise_continuous_features,
    load_and_clean_adult_data,
    stratified_train_test_split,
)
from adult_income.rules import get_knowledge_base


class ExperimentTests(unittest.TestCase):
    def test_public_input_and_split(self):
        data = discretise_continuous_features(load_and_clean_adult_data(DATA_DIR / "adult.data"))
        train, test = stratified_train_test_split(data)
        self.assertEqual((len(data), len(train), len(test)), (32537, 26029, 6508))
        self.assertEqual(int((test["income"] == ">50K").sum()), 1568)

    def test_rule_inventory(self):
        rules = get_knowledge_base()
        self.assertEqual(len({rule["id"] for rule in rules}), 18)
        self.assertEqual(sum(rule["layer"] == 1 for rule in rules), 8)

    def test_holdout_predictions(self):
        self.assertTrue(
            (DATA_DIR / "adult_test.csv").exists(),
            "Run python data-preprocessing.py before running the tests.",
        )
        results, attribution = evaluate_test_data()
        self.assertEqual(len(results), 5)
        expected = {
            "System A (Forward)": (751, 4700, 240, 817),
            "System B (Backward, tau=0.70)": (795, 4668, 272, 773),
            "System B (Backward, tau=0.90)": (294, 4913, 27, 1274),
        }
        for label, confusion in expected.items():
            with self.subTest(label=label):
                self.assertEqual(tuple(results[label][key] for key in ("TP", "TN", "FP", "FN")), confusion)
        highs = attribution.set_index("RuleID")
        self.assertEqual(int(highs.loc["L2_HIGH_5", "TruePositives"]), 310)
        self.assertEqual(int(highs["TruePositives"].sum()), 1198)


if __name__ == "__main__":
    unittest.main()
