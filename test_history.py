
from app import app
from database.db import get_scan_history

client = app.test_client()

print("=" * 45)
print("     LINKSHIELD HISTORY TEST")
print("=" * 45)

# Test history page
history_response = client.get("/history")

print("\nHistory Page:", history_response.status_code)

# Retrieve recent records
history = get_scan_history(5)

print("Recent Records:", len(history))

# Test individual scan detail pages
for record in history:

    scan_id = record["id"]

    response = client.get(f"/scan/{scan_id}")

    print(
        f"Scan ID {scan_id}:",
        response.status_code,
        "| Risk:",
        record["risk_level"]
    )

print("\n" + "=" * 45)
print("          TEST COMPLETED")
print("=" * 45)
