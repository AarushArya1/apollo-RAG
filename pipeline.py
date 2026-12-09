
from sentence_transformers import SentenceTransformer
import numpy as np
from google import genai
import re
import os
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

def parse(text):
    
    lines = text.splitlines() # returns a list of lines (strings) in the apollo text.

    return "\n".join(line for line in lines if line and "Download MP3" not in line) # we return a new version of text without empty lines and without MP3 lines
    # .join combines everything into a single string, and a new line is the seperator
    # even if this does split apart sentences, parsing will still make everything into words and then it will still return the same chunks. so, this is temporary.


def chunk_words(text, size, overlap):
    """ size: how many words are in each chunk."""
    """ overlap: how many words would be overlapped in two consecutive chunks."""

    words = text.split() # an array of words.
    # at this stage, text would already be parsed.
    chunks = [] # array containing strings.
    step = size - overlap
    index = 0
    while True:
        chunks.append(" ".join(words[index: index + size])) # even if this goes past the end of the list, it will safely put in remaining words without crashing.
        
        if index + size >= len(words):
            break # since we are at or past the end.

        index += step
        

    # we dont have to append here because there is never going to be stuff at the end.
    return chunks # list of strings
    

def embed(chunks):
   if os.path.exists("embeddings.npy"):
       return np.load("embeddings.npy")

   embeddings = model.encode(chunks, batch_size=32, normalize_embeddings = True)
   np.save("embeddings.npy", embeddings) # we save the embeddings in our vector database so we don't need to recalculate them every time.
   """ important: if we ever change anything (file), parsing, etc we need to delete embeddings.npy to recalculate in the future. """
   return embeddings

    
def retrieve(query: str, top_k: int = 3):
    """ retrieve the top_k chunks that are most similar to query"""


    text = ""
    with open("AS13_TEC.txt", "r", encoding="cp1252") as file: # we will change file.txt later 
        text = file.read()

    parsed_text = parse(text)
    chunks = chunk_words(parsed_text, 150, 30) # needed on every query (not just when embedding), since we return the chunk text below.
    embeddings = embed(chunks)
    query_embedding = model.encode(query, normalize_embeddings = True)
    similarities = embeddings @ query_embedding

    # np.argsort returns the indices of the values that would be the first top_k values if the array was sorted

    sorted_embedding_indices = np.argsort(similarities)[::-1]
    top_k_indices = sorted_embedding_indices[:top_k]

    
    # return [chunks[i] for i in top_k_indices]
    # we are actually not going to be just returning the chunk text, since we want the model to also get the chunk numbers as the input.
    # instead of returning an array of chunk strings we return an array of strings with both the chunk numbers and the chunk strings.
    return [f"[chunk {i}] \n {chunks[i]}" for i in top_k_indices]


def main(query: str):
    context = retrieve(query, 10)
    client = genai.Client()

    prompt = " Given the information below, answer the question about the Apollo 13 mission. Cite where you found the information from the context provided with the chunk number, timestamps and where available. Use ONLY the context for your information. For your information, CDR = Jim Lovell, CMP = Jack Swigert, LMP = Fred Haise, CC = CapCom (Mission Control). If you can't find the information from the provided context, simply state that instead of making something up."

    # we need to assemble the context, since right now, context is a list of strings
    assembled_context = "\n\n".join(context) 

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[prompt, assembled_context, query]

    )

    return response.text


def test_recall():

    # NOTE: Since this only tests chunk retrieval (finding top_k most similar chunks to the queries) and doesn't call the LLM, bad recalls are indicative of retrieval errors, NOT generation errors.



    # the test set consists of questions and gold (timestamps) that SHOULD be in the model's response.
    test_set = [
    # --- Launch & early mission ---
    ("What did the commander say right at liftoff?", "000:00:02"),            # CDR: "The clock is running."
    ("When did Swigert confirm he could hear Joe clearly?", "002:25:41"),     # CMP: "Read you loud and clear."

    # --- The accident ---
    ("What did the crew first say when the problem happened?", "055:55:20"),   # CDR: "...we've had a problem here."
    ("What electrical problem did Lovell report?", "055:55:35"),               # MAIN B BUS UNDERVOLT
    ("What did the gauge show for the second oxygen tank?", "056:08:57"),      # O2 quantity tank 2 reading zero
    ("Did the crew see anything escaping from the spacecraft?", "056:09:07"),  # "venting something out into... space"
    ("Which fuel cell was losing oxygen flow?", "056:57:07"),                  # fuel cell 3
    ("When did Mission Control first bring up using the LM as a lifeboat?", "057:24:12"),
    ("When did Lovell and Haise move into the lunar module?", "057:41:38"),    # CMP: "Fred and Jim are in the LM."
    ("What was the first call made using the lunar module's call sign?", "059:59:06"),  # "Houston; Aquarius"

    # --- Around the Moon ---
    ("Which lunar craters did Swigert point out?", "081:42:27"),               # Ptolemaeus and Alphonsus
    ("Did the crew complain about the temperature in the command module?", "082:00:18"),
    ("When did Houston warn that carbon dioxide was rising?", "082:52:51"),
    ("What did the crew hear about the S-IVB hitting the Moon?", "085:08:41"),

    # --- Survival on the way home ---
    ("Did Houston say they had enough CO2 filter canisters?", "106:36:56"),    # "plenty of lithium hydroxide"
    ("How long would the water supply last?", "106:35:14"),                    # good through 152 hours
    ("What was the carbon dioxide reading after the fix?", "106:50:13"),       # PCO2 1.6

    # --- Coming home ---
    ("What did Lovell see when they released the service module?", "138:04:57"),  # whole panel blown out
    ("How did Mission Control say goodbye to the lunar module?", "141:30:05"),    # "Farewell, Aquarius..."
    ("When did recovery forces report the parachutes?", "142:51:59"),             # "chutes look good"
    ]

    top_k = 10 # 5 most similar chunks are passed in to the model

    total_correct = 0
    for question_gold_pair in test_set:
        question = question_gold_pair[0]
        gold = question_gold_pair[1]
        result = retrieve(question, top_k)
        contains = False
        # now, retrieve returns a list of strings with chunk number and chunk text in each string.
        # if any of the chunks contain it, then that's good
        for resulting_string in result:
            if gold.lower() in resulting_string.lower():
                contains = True
                break
        if not contains:
            print(f"MISS: For the question {question}, we expected the resulting chunks to include {gold}")
        else:
            total_correct += 1

    total_recall = total_correct / len(test_set)
    print(f"The recall @k={top_k} chunks of the pipeline is {total_recall}")
    return total_recall

    




    

    
if __name__ == "__main__":
    print(main(input("Ask about Apollo 13: ")))

