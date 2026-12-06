import time
from typing import Any, Dict, List


class ForwardChainingEngine:
    """Data-driven bottom-up forward chaining engine with specificity & refractoriness."""

    def __init__(self, rules: List[Dict[str, Any]]):
        self.rules = rules

    @staticmethod
    def _matches(rule: Dict[str, Any], wm: Dict[str, Any]) -> bool:
        for attr, allowed in rule["conditions"].items():
            if attr not in wm:
                return False
            val = wm[attr]
            if allowed == ["NOT_US_OR_UNKNOWN"]:
                if val in ("United-States", "Unknown"):
                    return False
            elif val not in allowed:
                return False
        return True

    def infer(self, initial_facts: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        wm = dict(initial_facts)
        fired_ids = set()
        fired_l2: List[str] = []
        checks = 0

        while True:
            conflict_set = []
            for rule in self.rules:
                rid = rule["id"]
                if rid in fired_ids:
                    continue
                checks += len(rule["conditions"])
                if self._matches(rule, wm):
                    # Rank by specificity (number of conditions), then rule weight (CF)
                    conflict_set.append((len(rule["conditions"]), rule["cf"], rule))

            if not conflict_set:
                break

            conflict_set.sort(key=lambda item: (item[0], item[1]), reverse=True)
            _, _, winner = conflict_set[0]
            fired_ids.add(winner["id"])

            if winner["layer"] == 2:
                fired_l2.append(winner["id"])

            c_attr = winner["conclusion_attr"]
            if c_attr not in wm:
                wm[c_attr] = winner["conclusion_val"]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "prediction": wm.get("income", "<=50K"),
            "checks": checks,
            "latency_ms": latency_ms,
            "fired_l2": fired_l2,
        }


class BackwardChainingEngine:
    """Goal-driven top-down backward chaining engine with MYCIN Certainty Factors."""

    def __init__(self, rules: List[Dict[str, Any]], threshold: float = 0.75):
        self.threshold = threshold
        self.l1_by_attr: Dict[str, List[Dict[str, Any]]] = {}
        self.goal_rules: List[Dict[str, Any]] = []

        for rule in rules:
            if rule["layer"] == 1:
                self.l1_by_attr.setdefault(rule["conclusion_attr"], []).append(rule)
            elif (
                rule["layer"] == 2
                and rule["conclusion_attr"] == "income"
                and rule["conclusion_val"] == ">50K"
            ):
                self.goal_rules.append(rule)

    def _prove_subgoal(self, attr: str, wm: Dict[str, Any], state: Dict[str, int]) -> Any:
        if attr in wm:
            return wm[attr]

        for rule in self.l1_by_attr.get(attr, []):
            state["checks"] += 1
            cond_attr, allowed = next(iter(rule["conditions"].items()))
            val = wm.get(cond_attr)
            if val is None:
                continue

            matched = (
                val not in ("United-States", "Unknown")
                if allowed == ["NOT_US_OR_UNKNOWN"]
                else val in allowed
            )
            if matched:
                wm[attr] = rule["conclusion_val"]
                return wm[attr]

        wm[attr] = None
        return None

    def infer(self, initial_facts: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        wm = dict(initial_facts)
        state = {"checks": 0}
        matched_cfs: List[float] = []
        fired_l2: List[str] = []

        for rule in self.goal_rules:
            rule_satisfied = True
            for cond_attr, allowed in rule["conditions"].items():
                state["checks"] += 1
                val = self._prove_subgoal(cond_attr, wm, state)
                if val is None or val not in allowed:
                    rule_satisfied = False
                    break

            if rule_satisfied:
                matched_cfs.append(rule["cf"])
                fired_l2.append(rule["id"])

        # Sequential MYCIN Certainty Factor pooling: CF_comb = CF1 + CF2 * (1 - CF1)
        cf_combined = 0.0
        for cf in matched_cfs:
            cf_combined = cf_combined + cf * (1.0 - cf_combined)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        prediction = ">50K" if cf_combined >= self.threshold else "<=50K"

        return {
            "prediction": prediction,
            "cf": cf_combined,
            "checks": state["checks"],
            "latency_ms": latency_ms,
            "fired_l2": fired_l2,
        }