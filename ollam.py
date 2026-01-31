import ollama
response=ollama.generate(
    model="gemma3:4b",
    prompt="Write a poem about the sea in the style of Shakespeare.",
)
print(response['response'])