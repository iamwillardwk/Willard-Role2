#!/usr/bin/env python
"""
Run all Role 2 tests and generate a summary report.
Saves output to role2_test_results.txt
"""

import subprocess
import sys
import os

os.chdir(r'C:\Mediassist project\mediassist')

test_files = [
    'role2/tests/test_encoder.py',
    'role2/tests/test_expansion.py',
    'role2/tests/test_pipeline.py',
    'role2/tests/test_prompts.py',
    'role2/tests/test_retrieval.py',
]

report = []
report.append("=" * 80)
report.append("ROLE 2 TEST EXECUTION REPORT")
report.append("=" * 80)
report.append("")

total_passed = 0
total_failed = 0

for test_file in test_files:
    test_name = os.path.basename(test_file)
    report.append(f"\n### Running {test_name}...")
    
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', test_file, '-v', '--tb=no'],
        capture_output=True,
        text=True,
        timeout=120
    )
    
    # Parse output for pass/fail count
    output = result.stdout + result.stderr
    report.append(output)
    
    if 'passed' in output:
        report.append(f"✓ {test_name} completed\n")
    else:
        report.append(f"✗ {test_name} had issues\n")

report.append("\n" + "=" * 80)
report.append("END OF REPORT")
report.append("=" * 80)

# Write report
report_text = "\n".join(report)
with open('role2_test_results.txt', 'w') as f:
    f.write(report_text)

print(report_text)
print(f"\nReport saved to: role2_test_results.txt")
