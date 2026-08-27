import urllib.request
import json

boundary = '----CustomBoundary123'
file_path = 'data/sample_test.csv'

with open(file_path, 'rb') as f:
    file_bytes = f.read()

parts = [
    f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample_test.csv"\r\nContent-Type: text/csv\r\n\r\n'.encode('utf-8'),
    file_bytes,
    f'\r\n--{boundary}--\r\n'.encode('utf-8')
]
body = b''.join(parts)

req = urllib.request.Request('http://127.0.0.1:5000/api/upload', data=body)
req.add_header('Content-Type', f'multipart/form-data; boundary={boundary}')

with urllib.request.urlopen(req) as resp:
    print('Upload Status:', resp.status)
    res_json = json.loads(resp.read().decode())
    print('Response:', res_json)
