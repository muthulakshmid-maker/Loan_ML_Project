def calculate_keyword_score(resume_skills, required_skills):
    resume_skills = [skill.lower() for skill in resume_skills]
    required_skills = [skill.lower() for skill in required_skills]

    if not required_skills:
        return 0

    matched = sum(1 for skill in required_skills if skill in resume_skills)

    score = (matched / len(required_skills)) * 100
    return round(score, 2)


resume_skills = ["Python", "SQL", "Pandas", "Excel"]

required_skills = ["Python", "Django", "REST API", "SQL", "Git"]

score = calculate_keyword_score(resume_skills, required_skills)

print("Keyword Matching Score:", score)
