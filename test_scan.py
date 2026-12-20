
import re
from app import app

client = app.test_client()

# Test data for all five scanner types
tests = [
    (
        "url",
        "https://example.com"
    ),
    (
        "phishing",
        "https://paypal.login-example.com"
    ),
    (
        "job",
        "Pay registration fee to get guaranteed job"
    ),
    (
        "shopping",
        "Pay advance through bank transfer to get 90% discount"
    ),
    (
        "message",
        "Congratulations! You won a prize. Share your OTP now"
    )
]

# Get CSRF token
page = client.get("/")
html = page.data.decode()

match = re.search(
    r'name="csrf_token"\s+value="([^"]+)"',
    html
)

print("=" * 45)
print("       LINKSHIELD FULL SCAN TEST")
print("=" * 45)

if not match:
    print("ERROR: CSRF token not found.")

else:
    csrf_token = match.group(1)

    for scan_type, content in tests:

        response = client.post(
            "/scan",
            data={
                "csrf_token": csrf_token,
                "scan_type": scan_type,
                "content": content
            },
            follow_redirects=True
        )

        result_loaded = (
            b"risk" in response.data.lower()
            or b"score" in response.data.lower()
        )

        print("\nScanner:", scan_type.upper())
        print("HTTP Status:", response.status_code)
        print("Result Page:", result_loaded)

        if response.status_code == 200 and result_loaded:
            print("Status: PASSED")
        else:
            print("Status: CHECK REQUIRED")

print("\n" + "=" * 45)
print("          TEST COMPLETED")
print("=" * 45)
