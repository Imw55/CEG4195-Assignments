import subprocess

def test_cli_runs():
    result = subprocess.run(
        ["python", "L2/app.py", "--image", "L2/test.png"],
        capture_output=True,
        text=True
    )
    assert result.returncode == 0