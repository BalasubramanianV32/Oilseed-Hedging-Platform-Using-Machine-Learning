import pypdf

reader = pypdf.PdfReader('mini_project_report_oilseed.pdf (2).pdf')
text = ""
for i, page in enumerate(reader.pages):
    text += f"\n--- Page {i+1} ---\n"
    text += page.extract_text()

with open("report_text.txt", "w", encoding="utf-8") as f:
    f.write(text)
print("Done extracting text to report_text.txt")
