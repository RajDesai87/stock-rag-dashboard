import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_setup import ensure_processed_feature_data


class EnsureProcessedFeatureDataTests(unittest.TestCase):
    def test_generates_feature_dataset_when_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            project_root = Path(tmpdir)
            (project_root / "data" / "processed").mkdir(parents=True)
            (project_root / "src").mkdir(parents=True)
            (project_root / "src" / "create_features.py").write_text("print('generated')\n", encoding="utf-8")
            (project_root / "data" / "processed" / "news_with_sentiment.csv").write_text("ticker,trading_date\nAAPL,2024-01-01\n", encoding="utf-8")

            def _fake_run(*args, **kwargs):
                feature_file = project_root / "data" / "processed" / "final_features.csv"
                feature_file.write_text("Date,ticker\n2024-01-01,AAPL\n", encoding="utf-8")
                result = type("Proc", (), {"returncode": 0, "stdout": "generated", "stderr": ""})()
                return result

            with patch("src.data_setup.subprocess.run", side_effect=_fake_run) as mock_run:
                result = ensure_processed_feature_data(project_root=project_root)

                self.assertEqual(result["status"], "generated")
                self.assertTrue(any(str(call.args[0][-1]).endswith("create_features.py") for call in mock_run.call_args_list))


if __name__ == "__main__":
    unittest.main()
