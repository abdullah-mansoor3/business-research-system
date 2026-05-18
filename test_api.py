#!/usr/bin/env python
"""Quick test of the API to debug the second message issue."""
import sys
import subprocess
import time

# Test endpoints
BASE = "http://localhost:8000"

print("🧪 Testing API...")

# 1. Create session
print("\n1️⃣  Creating session...")
result = subprocess.run(
    ["curl", "-s", "-X", "POST", f"{BASE}/api/session"],
    capture_output=True,
    text=True
)
import json
session_data = json.loads(result.stdout)
session_id = session_data.get("session_id")
print(f"   Session: {session_id[:8]}...")

if not session_id:
    print("❌ Failed to create session")
    sys.exit(1)

# 2. Send first message
print("\n2️⃣  Sending first message: 'tell me about Tesla'...")
result = subprocess.run(
    ["curl", "-s", "-X", "POST", f"{BASE}/api/message",
     "-H", "Content-Type: application/json",
     "-d", json.dumps({"session_id": session_id, "message": "tell me about Tesla"})],
    capture_output=True,
    text=True,
    timeout=60
)
lines = result.stdout.split('\n')
event_count = len([l for l in lines if l.startswith('event:')])
print(f"   Received {event_count} SSE events")
# Show last few events
for line in lines[-10:]:
    if line.strip():
        print(f"   {line[:80]}")

time.sleep(1)

# 3. Send second message
print("\n3️⃣  Sending second message: 'what about its competitors'...")
result = subprocess.run(
    ["curl", "-s", "-X", "POST", f"{BASE}/api/message",
     "-H", "Content-Type: application/json",
     "-d", json.dumps({"session_id": session_id, "message": "what about its competitors"})],
    capture_output=True,
    text=True,
    timeout=60
)
lines = result.stdout.split('\n')
event_count = len([l for l in lines if l.startswith('event:')])
print(f"   Received {event_count} SSE events")
# Show all events for debugging
print("   Events:")
for line in lines:
    if line.startswith('event:'):
        print(f"   {line[:80]}")

if event_count == 0:
    print("❌ No events received for second message!")
    print("   Full response:")
    print(result.stdout[:500])
else:
    print("✅ Second message got events")

print("\n✅ Test complete")
