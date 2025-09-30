import pandas as pd
import numpy as np
np.random.seed(42)
n = 10000
age = np.random.randint(15, 26, n)
grade_level = np.random.choice(["HighSchool", "Undergrad", "Postgrad"], n, p=[0.4, 0.5, 0.1])
learning_style = np.random.choice(["Visual", "Auditory", "Reading/Writing", "Kinesthetic"], n)
study_hours = np.round(np.random.normal(3, 1.5, n), 1).clip(0, 8)
focus_span = np.random.choice(["Short", "Medium", "Long"], n, p=[0.3, 0.5, 0.2])
motivation = np.random.randint(1, 6, n)
preferred_time = np.random.choice(["Morning", "Afternoon", "Night"], n)
performance = np.round(np.random.normal(70, 15, n), 1).clip(0, 100)


def recommend_method(style, focus, motivation, perf, hours, grade):
    if perf > 80 and motivation >= 4:
        if style == "Visual":
            return np.random.choice(["Mind Maps", "Practice Quizzes"], p=[0.6, 0.4])
        elif style == "Auditory":
            return np.random.choice(["Group Study", "Practice Quizzes"], p=[0.5, 0.5])
        else:
            return "Practice Quizzes"

    if perf < 60 or motivation <= 2:
        if focus == "Short":
            return "Pomodoro"
        else:
            return np.random.choice(["Flashcards", "Group Study"], p=[0.6, 0.4])

    if 2 <= hours <= 4:
        if style == "Visual":
            return "Mind Maps"
        elif style == "Reading/Writing":
            return "Flashcards"
        else:
            return "Group Study"

    if hours > 5:
        return np.random.choice(["Practice Quizzes", "Mind Maps"], p=[0.7, 0.3])

    if grade == "HighSchool":
        return np.random.choice(["Flashcards", "Pomodoro"], p=[0.5, 0.5])
    elif grade == "Postgrad":
        return np.random.choice(["Practice Quizzes", "Group Study"], p=[0.7, 0.3])

    return np.random.choice(["Flashcards", "Mind Maps", "Group Study", "Pomodoro", "Practice Quizzes"])


recommended_method = [
    recommend_method(ls, fs, m, p, h, g)
    for ls, fs, m, p, h, g in zip(learning_style, focus_span, motivation, performance, study_hours, grade_level)
]
df = pd.DataFrame({
    "Age": age,
    "Grade_Level": grade_level,
    "Learning_Style": learning_style,
    "Study_Hours": study_hours,
    "Focus_Span": focus_span,
    "Motivation_Level": motivation,
    "Preferred_Time": preferred_time,
    "Performance": performance,
    "Recommended_Method": recommended_method
})
print(df["Recommended_Method"].value_counts(normalize=True))
df.to_csv("student_study_data.csv", index=False)
print(" Dataset saved as student_study_data.csv")
