from app import app
from database.db import get_scan_history

client = app.test_client()

history = get_scan_history(5)

if not history:
    print("No scan records found.")
else:
    scan_id = history[0]["id"]

    response = client.get(f"/report/{scan_id}")

    print("Scan ID:", scan_id)
    print("PDF Status:", response.status_code)
    print("Content Type:", response.content_type)
    print("Valid PDF:", response.data.startswith(b"%PDF-"))
    print("PDF Size:", len(response.data), "bytes")
    print(
        "Download Header:",
        response.headers.get("Content-Disposition")
    )