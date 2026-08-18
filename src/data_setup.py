import os
import subprocess
import sys
from pathlib import Path


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_paths(project_root=None):
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    processed_dir = root / "data" / "processed"
    feature_path = processed_dir / "final_features.csv"
    news_sentiment_path = processed_dir / "news_with_sentiment.csv"
    return root, processed_dir, feature_path, news_sentiment_path


def ensure_processed_directory(project_root=None):
    _, processed_dir, _, _ = _resolve_paths(project_root)
    processed_dir.mkdir(parents=True, exist_ok=True)
    return processed_dir


def ensure_processed_feature_data(project_root=None):
    """Create the final feature matrix when deploy environments are missing generated artifacts."""
    root, _, feature_path, news_sentiment_path = _resolve_paths(project_root)

    if feature_path.exists():
        return {"status": "ready", "path": str(feature_path)}

    ensure_processed_directory(root)

    if not news_sentiment_path.exists():
        return {
            "status": "missing",
            "path": str(feature_path),
            "message": "Processed news sentiment data is missing. Run the pipeline locally or in CI before deployment.",
        }

    try:
        result = subprocess.run(
            [sys.executable, str(root / "src" / "create_features.py")],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        if feature_path.exists():
            return {"status": "generated", "path": str(feature_path), "output": result.stdout}

        stderr = result.stderr.strip() or result.stdout.strip() or "Unknown error"
        return {
            "status": "failed",
            "path": str(feature_path),
            "message": f"Automatic feature generation failed: {stderr}",
        }
    except Exception as exc:
        return {
            "status": "failed",
            "path": str(feature_path),
            "message": f"Automatic feature generation failed: {exc}",
        }


if __name__ == "__main__":
    print(ensure_processed_feature_data())
