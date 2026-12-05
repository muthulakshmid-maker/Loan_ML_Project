from pathlib import Path
import fitz
from PIL import Image, ImageDraw

RESUME_DIR = Path("resumes")
RESUME_DIR.mkdir(exist_ok=True)

resumes = {
    "resume_01.txt": """Name: Arun Kumar
Email: arun@example.com
Skills: Python, SQL, Pandas, Excel
Experience: 2 years as a Data Analyst
Education: B.Sc. Computer Science
Strengths: Data analysis, problem solving
Gaps: No cloud experience mentioned
""",
    "resume_02.txt": """Name: Priya Sharma
Skills: Java, Spring Boot, MySQL
Experience: 3 years as a Software Developer
Education: B.E. Computer Science
Strengths: Backend development, teamwork
Gaps: No machine learning experience mentioned
""",
    "resume_03.txt": """Name: Rahul Verma
Skills: HTML, CSS, JavaScript, React
Experience: 1 year as a Frontend Developer
Education: BCA
Strengths: UI development, communication
Gaps: No testing framework mentioned
""",
    "resume_04.txt": """Name: Meena R
Skills: Python, Machine Learning, NumPy
Experience: 4 years as an ML Engineer
Education: M.Sc. Data Science
Strengths: Model development, data preprocessing
Gaps: No deployment experience mentioned
""",
}

for filename, content in resumes.items():
    (RESUME_DIR / filename).write_text(content, encoding="utf-8")

pdf_resumes = {
    "resume_05.pdf": """Name: Karthik S
Skills: C++, Python, Git
Experience: 2 years as a Junior Developer
Education: B.E. Information Technology
Strengths: Debugging, collaboration
Gaps: No database experience mentioned
""",
    "resume_06.pdf": """Name: Divya N
Skills: SQL, Power BI, Tableau
Experience: 5 years as a Business Analyst
Education: MBA
Strengths: Reporting, stakeholder communication
Gaps: No programming language mentioned
""",
    "resume_07.pdf": """Name: Naveen P
Skills: Python, Django, PostgreSQL
Experience: 3 years as a Web Developer
Education: B.Tech Information Technology
Strengths: API development, problem solving
Gaps: No frontend framework mentioned
""",
}

for filename, content in pdf_resumes.items():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), content, fontsize=12)
    doc.save(RESUME_DIR / filename)
    doc.close()

# Create an image-only PDF to simulate a scanned resume
image = Image.new("RGB", (800, 1000), "white")
draw = ImageDraw.Draw(image)

scanned_text = """Name: Suresh B
Skills: Python, Excel, Data Entry
Experience: 1 year as an Assistant
Education: B.Com
Strengths: Accuracy, organization
Gaps: No technical projects mentioned
"""

draw.text((50, 50), scanned_text, fill="black")

image_path = RESUME_DIR / "scanned_resume.png"
image.save(image_path)

doc = fitz.open()
page = doc.new_page()
page.insert_image(page.rect, filename=str(image_path))
doc.save(RESUME_DIR / "resume_08_scanned.pdf")
doc.close()

# Remove the temporary image
image_path.unlink()

print("Created 8 sample resumes successfully!")
