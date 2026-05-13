#!/usr/bin/env python
"""Quick test runner to check if Role 2 modules import correctly."""

import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

def test_imports():
    """Test if all Role 2 modules can be imported."""
    failures = []
    
    modules_to_test = [
        ('retrieval.encoder', 'preprocess_query, encode_query'),
        ('retrieval.searcher', 'STGSearcher, RetrievedChunk'),
        ('expansion.synonyms', 'expand_with_synonyms'),
        ('reranking.reranker', 'rerank'),
        ('prompts.builder', 'build_prompt'),
        ('evaluation.metrics', 'precision_at_k, recall_at_k'),
    ]
    
    for module_name, expected_attrs in modules_to_test:
        try:
            module = __import__(module_name, fromlist=[''])
            print(f"✓ {module_name}")
        except ImportError as e:
            print(f"✗ {module_name}: {e}")
            failures.append((module_name, str(e)))
        except Exception as e:
            print(f"✗ {module_name}: {type(e).__name__}: {e}")
            failures.append((module_name, f"{type(e).__name__}: {e}"))
    
    if failures:
        print(f"\n{len(failures)} module(s) failed to import.")
        return 1
    else:
        print(f"\nAll {len(modules_to_test)} modules imported successfully!")
        return 0

if __name__ == '__main__':
    sys.exit(test_imports())
