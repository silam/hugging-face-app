from datasets import load_dataset
# Load the "validation" split of the TIGER-Lab/MMLU-Pro dataset
my_dataset = load_dataset("TIGER-Lab/MMLU-Pro", split="validation")

# Display dataset details
print(my_dataset)


wikipedia = load_dataset("wikimedia/wikipedia", "20231101.ady")

print(wikipedia)
# Filter the documents
filtered = wikipedia.filter(lambda row: "Елыр" in row["title"])

print(filtered)
# Create a sample dataset
example = filtered.select(range(1))

print(example[0]["text"])

