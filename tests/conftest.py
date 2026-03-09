"""
pytest configuration — ensure src/ is on sys.path so that
'import tsyganenko' resolves to src/tsyganenko/ without requiring
an editable install.
"""
import sys
import os

# Insert the src/ directory at the front of sys.path
_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)
