
from app import app

client = app.test_client()

response = client.get("/")
print("Homepage:", response.status_code)
print("CSRF Token:", b"csrf_token" in response.data)

response = client.post(
    "/scan",
    data={
        "scan_type": "job",
        "content": "Test job offer"
    }
)
print("POST Without Token:", response.status_code)

response = client.get("/history")
print("History:", response.status_code)
print("Clear History Token:", b"csrf_token" in response.data)
