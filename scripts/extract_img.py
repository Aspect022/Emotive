import re
with open('cogprofile_v2_report.html', 'r', encoding='utf-8') as f:
    content = f.read()
m = re.search(r'src="(data:image/png;base64,[^"]+)"', content)
if m:
    img = m.group(1)
    with open('scripts/img_b64.txt', 'w') as out:
        out.write(img)
    print('Extracted image, length:', len(img))
else:
    print('No image found')
