import unittest

from tools.build_pranet_protocol import development_split, validate_counts


def row(dataset, sample_id, sequence_id=""):
    return {
        "dataset": dataset,
        "sample_id": sample_id,
        "sequence_id": sequence_id,
        "split": "train_full",
        "role": "final_training",
    }


class PraNetProtocolTest(unittest.TestCase):
    def test_clinic_sequences_do_not_cross_development_split(self):
        rows = [row("Kvasir-SEG", f"k/{index}") for index in range(20)]
        rows += [
            row("CVC-ClinicDB", f"c/{sequence}/{frame}", sequence)
            for sequence in ("1", "2", "3", "4")
            for frame in range(5)
        ]
        train, val = development_split(rows, val_fraction=0.25, seed=42)
        train_sequences = {
            item["sequence_id"] for item in train
            if item["dataset"] == "CVC-ClinicDB"
        }
        val_sequences = {
            item["sequence_id"] for item in val
            if item["dataset"] == "CVC-ClinicDB"
        }
        self.assertFalse(train_sequences & val_sequences)
        self.assertTrue(val_sequences)

    def test_nonstandard_counts_require_explicit_debug_flag(self):
        with self.assertRaises(RuntimeError):
            validate_counts([], [], allow_nonstandard_counts=False)
        warnings = validate_counts([], [], allow_nonstandard_counts=True)
        self.assertTrue(warnings)


if __name__ == "__main__":
    unittest.main()
