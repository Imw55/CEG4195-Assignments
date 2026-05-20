from transformers import pipeline

def prompt_gen(alergies, diet_pref):

    prompt = f"""
### Instruction
You are a professional chef.

Create a personalized dinner recipe.

Follow these rules in order:
- Avoid allergies: {alergies}
- Follow diet: {diet_pref}
- Generate a NEW recipe
- Do not copy the example

### Example

Allergies: peanuts
Diet: vegetarian

Recipe Name: Veggie Pasta
Ingredients:
- pasta
- tomato
Instructions:
1. Boil pasta
2. Add sauce

### Task

Allergies: {alergies}
Diet: {diet_pref}

### Answer
Recipe Name:
"""
    return prompt

generator = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device=-1
)

allergies = input("Input allergies: ")
pref = input("Input dietary preferences: ")

prompt = prompt_gen(allergies, pref)

result = generator(
    prompt,
    max_length=1000,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.2
)

text = result[0]["generated_text"]

response = text.split("### Answer")[-1].strip()

with open(r"C:\Github\CEG4195\A9\recipe_output.txt", "w") as f:
    f.write("PROMPT:\n")
    f.write(prompt)
    f.write("\n\nRESPONSE:\n")
    f.write(response)

print("Done")