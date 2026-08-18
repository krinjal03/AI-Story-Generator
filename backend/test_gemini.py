from app.services.story_analyzer import StoryAnalyzer

analyzer = StoryAnalyzer()

result = analyzer.analyze_story(
    "Arjun jungle mein gaya aur usne ek dragon dekha."
)

print(result)