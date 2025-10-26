import os
import re
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
import google.generativeai as genai
from typing import List

# ============================================
# 1. CONFIGURATION
# ============================================

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("⚠️ Clé API Gemini manquante ! Ajoute-la dans ton fichier .env")
genai.configure(api_key=api_key)

GEMINI_MODEL = "models/gemini-2.5-flash"
model = genai.GenerativeModel(GEMINI_MODEL)

TEXT_PATH = "elan_bearnais.txt"


# Paramètres du RAG
EMBED_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
MAX_CHUNK_WORDS = 120
CHUNK_OVERLAP = 30
TFIDF_PREFILTER_K = 50
FINAL_TOP_K = 5
SEMANTIC_WEIGHT = 0.7
LEXICAL_WEIGHT = 1 - SEMANTIC_WEIGHT
COMBINED_THRESHOLD = 0.03


# ============================================
# 2. CHARGEMENT ET PRÉPARATION DU TEXTE
# ============================================

def clean_line(s: str) -> str:
    s = s.strip()
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'[•·\-\–\—]', ' ', s)
    return s


with open(TEXT_PATH, "r", encoding="utf-8") as f:
    lines = [clean_line(l) for l in f.readlines() if l.strip()]


def make_passages_from_lines(lines: List[str],
                             max_chunk_words: int = MAX_CHUNK_WORDS,
                             overlap: int = CHUNK_OVERLAP):
    """Fusionne les titres et paragraphes pour créer des chunks cohérents."""
    merged = []
    i = 0
    while i < len(lines):
        line = lines[i]
        word_count = len(line.split())
        if word_count <= 12 and i + 1 < len(lines):
            merged_line = line + " — " + lines[i + 1]
            merged.append(merged_line)
            i += 2
        else:
            merged.append(line)
            i += 1

    all_text = " \n".join(merged)
    words = all_text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + max_chunk_words
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        start += max_chunk_words - overlap

    # éviter les doublons
    seen, unique_chunks = set(), []
    for c in chunks:
        key = c[:300]
        if key not in seen:
            unique_chunks.append(c)
            seen.add(key)
    return unique_chunks


print("🧩 Découpage du texte en passages...")
passages = make_passages_from_lines(lines)
print(f"📘 Nombre de passages créés : {len(passages)}")


# ============================================
# 3. CRÉATION DES EMBEDDINGS ET INDEXATION
# ============================================

print("🔢 Chargement du modèle d'embeddings :", EMBED_MODEL_NAME)
embed_model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")

print("🔢 Calcul des embeddings...")
embeddings = embed_model.encode(passages, convert_to_numpy=True, show_progress_bar=True)
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
norms[norms == 0] = 1e-9
embeddings_norm = embeddings / norms

dim = embeddings_norm.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings_norm.astype("float32"))
print(f"📊 Index FAISS créé ({index.ntotal} vecteurs)")

print("📈 Construction du modèle TF-IDF...")
tfidf_vectorizer = TfidfVectorizer(max_features=30000)
tfidf_matrix = tfidf_vectorizer.fit_transform(passages)


# ============================================
# 4. RECHERCHE HYBRIDE : TF-IDF + EMBEDDINGS
# ============================================

def find_relevant_context(question: str,
                          top_k_final: int = FINAL_TOP_K,
                          tfidf_k: int = TFIDF_PREFILTER_K):
    q = clean_line(question)
    q_tfidf = tfidf_vectorizer.transform([q])
    lexical_sims = (tfidf_matrix @ q_tfidf.T).toarray().ravel()
    top_lex_idx = np.argsort(-lexical_sims)[:tfidf_k]

    q_emb = embed_model.encode([q], convert_to_numpy=True)
    q_emb_norm = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-9)
    D, I = index.search(np.asarray(q_emb_norm).astype("float32"), tfidf_k)
    faiss_idx = I[0]
    faiss_scores = D[0]

    candidate_indices = []
    for idx in faiss_idx:
        if idx not in candidate_indices:
            candidate_indices.append(idx)
    for idx in top_lex_idx:
        if idx not in candidate_indices:
            candidate_indices.append(idx)

    final_scores = []
    for idx in candidate_indices:
        sem = float(np.dot(q_emb_norm[0], embeddings_norm[idx]))
        lex = float(lexical_sims[idx])
        combined = SEMANTIC_WEIGHT * sem + LEXICAL_WEIGHT * lex
        final_scores.append((idx, sem, lex, combined))

    final_scores.sort(key=lambda x: x[3], reverse=True)

    selected = [passages[idx] for idx, s, l, c in final_scores if c >= COMBINED_THRESHOLD]
    if not selected:
        selected = [passages[idx] for idx, s, l, c in final_scores[:top_k_final]]

    unique_selected = []
    for p in selected:
        if p not in unique_selected:
            unique_selected.append(p)
        if len(unique_selected) >= top_k_final:
            break

    return unique_selected


# ============================================
# 5. GEMINI : SYNTHÈSE & RÉPONSE
# ============================================

def summarize_passages(passages):
    combined_text = "\n\n".join(passages)
    prompt = f"""
Tu es un assistant francophone.
Résume ce texte pour en garder uniquement les informations utiles à un chatbot professionnel.
Préserve les éléments essentiels et les faits précis.

Texte :
{combined_text}
"""
    response = model.generate_content(prompt)
    return response.text.strip()


def generate_answer(context_summary, question):
    prompt = f"""
Tu es un assistant IA expert et amical.
Réponds à la question en t’appuyant uniquement sur le contexte fourni et tes connaissances générales.
Rédige une réponse claire et concise.

Contexte :
{context_summary}

Question :
{question}

Réponse :
"""
    response = model.generate_content(prompt)
    return response.text.strip()


# ============================================
# 6. TEST FINAL
# ============================================

if __name__ == "__main__":
    question = "Quel est le but de cette entreprise ?"

    print("\n🔍 Recherche du contexte pertinent...")
    passages = find_relevant_context(question)
    print(f"\n=== PASSAGES RETROUVÉS ({len(passages)}) ===")
    print("\n---\n".join(passages))

    print("\n🧠 Résumé du contexte...")
    context_summary = summarize_passages(passages)
    print("\n=== CONTEXTE RÉSUMÉ ===\n")
    print(context_summary)

    print("\n💬 Génération de la réponse finale...")
    answer = generate_answer(context_summary, question)
    print("\n=== RÉPONSE GÉNÉRÉE ===\n")
    print(answer)
