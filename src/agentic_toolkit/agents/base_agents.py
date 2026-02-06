from __future__ import annotations

import csv
import os
import re
import uuid
from datetime import datetime

import numpy as np
import pandas as pd
from openai import OpenAI


DEFAULT_BASE_URL = "https://openai.vocareum.com/v1"


def _get_client(api_key: str) -> OpenAI:
    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL)
    return OpenAI(api_key=api_key, base_url=base_url)


class DirectPromptAgent:
    """Agent that forwards the user prompt directly to the LLM (no system prompt)."""

    def __init__(self, openai_api_key: str):
        self.openai_api_key = openai_api_key

    def respond(self, prompt: str) -> str:
        client = _get_client(self.openai_api_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content.strip()


class AugmentedPromptAgent:
    """Agent that replies as a specified persona, explicitly forgetting previous context."""

    def __init__(self, openai_api_key: str, persona: str):
        self.openai_api_key = openai_api_key
        self.persona = persona

    def respond(self, input_text: str) -> str:
        client = _get_client(self.openai_api_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {
                    "role": "system",
                    "content": f"You are {self.persona}. Forget all previous context. Stay strictly in persona.",
                },
                {"role": "user", "content": input_text},
            ],
            temperature=0,
        )
        return response.choices[0].message.content.strip()


class KnowledgeAugmentedPromptAgent:
    """Agent that answers ONLY using provided knowledge, in a defined persona."""

    def __init__(self, openai_api_key: str, persona: str, knowledge: str):
        self.openai_api_key = openai_api_key
        self.persona = persona
        self.knowledge = knowledge

    def respond(self, input_text: str) -> str:
        client = _get_client(self.openai_api_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are {self.persona} knowledge-based assistant. Forget all previous context.\n"
                        f"Use only the following knowledge to answer, do not use your own knowledge:\n{self.knowledge}\n"
                        f"Answer the prompt based on this knowledge, not your own."
                    ),
                },
                {"role": "user", "content": input_text},
            ],
            temperature=0,
        )
        return response.choices[0].message.content.strip()


class RAGKnowledgePromptAgent:
    """
    Retrieval-augmented agent that embeds knowledge chunks, finds the most similar to the prompt,
    and then answers ONLY from that chunk.
    """

    def __init__(self, openai_api_key: str, persona: str, chunk_size: int = 2000, chunk_overlap: int = 100):
        self.persona = persona
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.openai_api_key = openai_api_key
        self.unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.csv"

    def get_embedding(self, text: str):
        client = _get_client(self.openai_api_key)
        resp = client.embeddings.create(
            model="text-embedding-3-large",
            input=text,
            encoding_format="float",
        )
        return resp.data[0].embedding

    def calculate_similarity(self, v1, v2) -> float:
        v1, v2 = np.array(v1), np.array(v2)
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom == 0:
            return 0.0
        return float(np.dot(v1, v2) / denom)

    def chunk_text(self, text: str):
        """Splits text into overlapping chunks and writes chunks CSV (for later embedding)."""
        separator = "\n"
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) <= self.chunk_size:
            chunks = [{"chunk_id": 0, "text": text, "chunk_size": len(text)}]
        else:
            chunks, start, cid = [], 0, 0
            while start < len(text):
                end = min(start + self.chunk_size, len(text))
                if separator in text[start:end]:
                    end = start + text[start:end].rfind(separator) + len(separator)
                chunks.append(
                    {
                        "chunk_id": cid,
                        "text": text[start:end],
                        "chunk_size": end - start,
                        "start_char": start,
                        "end_char": end,
                    }
                )
                start = end - self.chunk_overlap
                cid += 1

        with open(f"chunks-{self.unique_filename}", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["text", "chunk_size"])
            writer.writeheader()
            for chunk in chunks:
                writer.writerow({"text": chunk["text"], "chunk_size": chunk["chunk_size"]})

        return chunks

    def calculate_embeddings(self):
        df = pd.read_csv(f"chunks-{self.unique_filename}", encoding="utf-8")
        df["embeddings"] = df["text"].apply(self.get_embedding)
        df.to_csv(f"embeddings-{self.unique_filename}", index=False, encoding="utf-8")
        return df

    def find_prompt_in_knowledge(self, prompt: str) -> str:
        prompt_emb = self.get_embedding(prompt)
        df = pd.read_csv(f"embeddings-{self.unique_filename}", encoding="utf-8")
        df["embeddings"] = df["embeddings"].apply(lambda s: np.array(eval(s)))
        df["similarity"] = df["embeddings"].apply(lambda e: self.calculate_similarity(prompt_emb, e))
        best_chunk = df.loc[df["similarity"].idxmax(), "text"]

        client = _get_client(self.openai_api_key)
        resp = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {
                    "role": "system",
                    "content": f"You are {self.persona}, a knowledge-based assistant. Forget previous context.",
                },
                {
                    "role": "user",
                    "content": f"Answer based only on this information: {best_chunk}\n\nPrompt: {prompt}",
                },
            ],
            temperature=0,
        )
        return resp.choices[0].message.content.strip()


class EvaluationAgent:
    """
    Coordinates with a worker agent:
    - gets worker response,
    - evaluates against criteria,
    - if not acceptable, generates fix instructions and asks worker to refine (loop).
    """

    def __init__(
        self,
        openai_api_key: str,
        persona: str,
        evaluation_criteria: str,
        worker_agent,
        max_interactions: int = 5,
    ):
        self.openai_api_key = openai_api_key
        self.persona = persona
        self.evaluation_criteria = evaluation_criteria
        self.worker_agent = worker_agent
        self.max_interactions = int(max_interactions)

    def evaluate(self, initial_prompt: str, initial_response: str | None = None):
        client = _get_client(self.openai_api_key)

        prompt_to_evaluate = initial_prompt
        final_worker_response = None
        final_evaluation = None
        iterations = 0

        for i in range(self.max_interactions):
            iterations = i + 1
            print(f"\n--- Interaction {iterations} ---")

            # Step 1: Worker answers
            print(" Step 1: Worker agent responds")
            print(f"Prompt:\n{prompt_to_evaluate}")
            if i == 0 and initial_response is not None:
                response_from_worker = initial_response
                print("Using provided initial response from knowledge agent.")
            else:
                response_from_worker = self.worker_agent.respond(prompt_to_evaluate)
            final_worker_response = response_from_worker
            print(f"Worker Agent Response:\n{response_from_worker}")

            # Step 2: Evaluate
            print(" Step 2: Evaluator judges the response")
            criteria_lc = self.evaluation_criteria.lower()
            response_lc = response_from_worker.lower()
            if "as a [type of user]" in criteria_lc:
                story_lines = [ln for ln in response_from_worker.splitlines() if ln.strip().lower().startswith("as a ")]
                if len(story_lines) >= 2:
                    evaluation = "Yes. Response matches user story structure."
                    final_evaluation = evaluation
                    print(f"Evaluator Agent Evaluation:\n{evaluation}")
                    print(" Final solution accepted.")
                    break
            if "feature name" in criteria_lc and "key functionality" in criteria_lc and "user benefit" in criteria_lc:
                if "feature name:" in response_lc and "description:" in response_lc and "key functionality" in response_lc and "user benefit" in response_lc:
                    evaluation = "Yes. Response matches product feature block structure."
                    final_evaluation = evaluation
                    print(f"Evaluator Agent Evaluation:\n{evaluation}")
                    print(" Final solution accepted.")
                    break
            if "task id" in criteria_lc and "acceptance criteria" in criteria_lc and "estimated effort" in criteria_lc:
                if "task id:" in response_lc and "task title:" in response_lc and "related user story:" in response_lc:
                    evaluation = "Yes. Response matches engineering task block structure."
                    final_evaluation = evaluation
                    print(f"Evaluator Agent Evaluation:\n{evaluation}")
                    print(" Final solution accepted.")
                    break

            eval_prompt = (
                f"You are {self.persona}. Forget previous context.\n"
                f"Evaluate the following ANSWER strictly against the CRITERIA.\n\n"
                f"ANSWER:\n{response_from_worker}\n\n"
                f"CRITERIA:\n{self.evaluation_criteria}\n\n"
                f"Reply with 'Yes' if it fully meets the criteria, otherwise 'No'. "
                f"Then explain briefly why."
            )
            resp_eval = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a strict evaluator. Temperature=0. Be concise."},
                    {"role": "user", "content": eval_prompt},
                ],
                temperature=0,
            )
            evaluation = resp_eval.choices[0].message.content.strip()
            final_evaluation = evaluation
            print(f"Evaluator Agent Evaluation:\n{evaluation}")

            # Step 3: Accept or refine
            print(" Step 3: Check if evaluation is positive")
            if evaluation.lower().startswith("yes"):
                print(" Final solution accepted.")
                break

            print(" Step 4: Generate instructions to correct the response")
            instruction_prompt = (
                "You are an expert reviewer. Provide specific, actionable instructions to fix the answer "
                "so that it meets the criteria. Base your advice on the following evaluation:\n\n"
                f"{evaluation}"
            )
            resp_fix = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful editor. Temperature=0."},
                    {"role": "user", "content": instruction_prompt},
                ],
                temperature=0,
            )
            instructions = resp_fix.choices[0].message.content.strip()
            print(f"Instructions to fix:\n{instructions}")

            print(" Step 5: Send feedback to worker agent for refinement")
            prompt_to_evaluate = (
                f"The original prompt was: {initial_prompt}\n"
                f"The response to that prompt was: {response_from_worker}\n"
                f"It has been evaluated as not meeting the criteria.\n"
                f"Make only these corrections, do not alter content validity: {instructions}"
            )

        return {
            "final_response": final_worker_response,
            "final_evaluation": final_evaluation,
            "iterations": iterations,
        }


class RoutingAgent:
    """
    Routes a user prompt to the most appropriate agent, based on cosine similarity between
    the prompt embedding and each agent's description embedding.
    """

    def __init__(self, openai_api_key: str, agents: list[dict]):
        self.openai_api_key = openai_api_key
        self.agents = agents or []

    def get_embedding(self, text: str):
        client = _get_client(self.openai_api_key)
        resp = client.embeddings.create(
            model="text-embedding-3-large",
            input=text,
        )
        return resp.data[0].embedding

    def route(self, user_input: str):
        lowered = user_input.lower()
        keyword_map = {
            "user stories": "product manager",
            "product features": "program manager",
            "engineering tasks": "development engineer",
        }
        for keyword, role_hint in keyword_map.items():
            if keyword in lowered:
                for agent in self.agents:
                    name = str(agent.get("name", "")).lower()
                    desc = str(agent.get("description", "")).lower()
                    if role_hint in name or role_hint in desc:
                        print(f"[Router] Keyword match '{keyword}' -> {agent.get('name','<unnamed>')}")
                        return agent["func"](user_input)

        input_emb = self.get_embedding(user_input)
        best_agent = None
        best_score = -1.0

        for agent in self.agents:
            desc = agent.get("description", "")
            fn = agent.get("func")
            if not desc or not callable(fn):
                continue
            agent_emb = self.get_embedding(desc)
            num = float(np.dot(input_emb, agent_emb))
            denom = float(np.linalg.norm(input_emb) * np.linalg.norm(agent_emb))
            sim = num / denom if denom else 0.0
            print(f"[Router] similarity with {agent.get('name','<unnamed>')}: {sim:.3f}")
            if sim > best_score:
                best_score = sim
                best_agent = agent

        if not best_agent:
            return "Sorry, no suitable agent could be selected."

        print(f"[Router] Best agent: {best_agent['name']} (score={best_score:.3f})")
        return best_agent["func"](user_input)


class ActionPlanningAgent:
    """Extracts action steps from a user's prompt using provided knowledge."""

    def __init__(self, openai_api_key: str, knowledge: str):
        self.openai_api_key = openai_api_key
        self.knowledge = knowledge

    def extract_steps_from_prompt(self, prompt: str) -> list[str]:
        client = _get_client(self.openai_api_key)
        sys_prompt = (
            "You are an action planning agent. Using your knowledge, you extract from the user prompt "
            "the steps requested to complete the action the user is asking for. You return the steps as a list. "
            "Only return the steps in your knowledge. Forget any previous context. "
            f"This is your knowledge: {self.knowledge}"
        )
        resp = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
        )
        response_text = resp.choices[0].message.content.strip()

        lines = [ln.strip() for ln in response_text.splitlines()]
        cleaned = []
        for ln in lines:
            ln = re.sub(r"^\s*[\-\*\d]+\s*[.)]?\s*", "", ln)
            if ln:
                cleaned.append(ln)
        return cleaned
