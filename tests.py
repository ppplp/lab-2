import tempfile
import unittest
from pathlib import Path

from pandas_tasks import analyze_titanic
from correlation_tasks import analyze_brain_correlations
from grader_contracts.pandas_tasks import TitanicInput
from grader_contracts.correlation_tasks import BrainDataInput


class Lab2Tests(unittest.TestCase):
    def test_titanic_summary(self):
        csv_text = (
            "Survived,Pclass,Age,Fare\n"
            "1,1,40,100\n"
            "0,1,,50\n"
            "1,2,20,20\n"
            "0,2,35,10\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "titanic.csv"
            path.write_text(csv_text, encoding="utf-8")
            result = analyze_titanic(TitanicInput(str(path)))
        self.assertEqual(result.row_count, 4)
        self.assertEqual(result.missing_by_column["Age"], 1)
        self.assertEqual(result.adults_over_30_count, 2)
        self.assertAlmostEqual(result.mean_age_by_pclass[1], 40.0)
        self.assertAlmostEqual(result.survival_rate_by_pclass[2], 0.5)
        self.assertEqual(result.highest_fares, [100.0, 50.0, 20.0, 10.0])

    def test_brain_correlations(self):
        content = (
            "Gender\tFSIQ\tVIQ\tPIQ\tWeight\tHeight\tMRI_Count\n"
            "Female\t100\t90\t110\t60\t160\t800000\n"
            "Female\t110\t100\t120\t62\t162\t820000\n"
            "Male\t90\t95\t85\t70\t170\t900000\n"
            "Male\t100\t105\t95\t72\t172\t950000\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "brainsize.txt"
            path.write_text(content, encoding="utf-8")
            result = analyze_brain_correlations(BrainDataInput(str(path)))
        self.assertEqual(result.men_count, 2)
        self.assertEqual(result.women_count, 2)
        self.assertEqual(set(result.women_mri_correlation), {"FSIQ", "VIQ", "PIQ", "Weight", "Height"})
        self.assertTrue(result.strongest_mri_feature)

if __name__ == "__main__":
    unittest.main(verbosity=2)
