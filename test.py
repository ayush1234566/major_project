# save as test_wiki.py
import requests
r = requests.get("https://en.wikipedia.org/api/rest_v1/page/summary/Narendra_Modi")
print("Status:", r.status_code)
print("Response:", r.text[:200])