import unittest

from smallpolyp.config import apply_overrides, deep_merge


class ConfigTest(unittest.TestCase):
    def test_dotted_override_preserves_original(self):
        original = {"trainer": {"epochs": 2}, "seed": 1}
        updated = apply_overrides(original, ["trainer.epochs=4", "device=cpu"])
        self.assertEqual(original["trainer"]["epochs"], 2)
        self.assertEqual(updated["trainer"]["epochs"], 4)
        self.assertEqual(updated["device"], "cpu")

    def test_deep_merge(self):
        merged = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}})
        self.assertEqual(merged, {"a": {"b": 3, "c": 2}})


if __name__ == "__main__":
    unittest.main()
