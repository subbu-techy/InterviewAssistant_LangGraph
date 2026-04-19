# =============================================================================
# Interview Assistant -- A LangGraph Learning Project
# Created By - Subbu
# =============================================================================

import sys
import operator
import json
from typing import Annotated

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()

class InterviewAssistAgent(BaseModel):
    job_level: str = ""
    urgency_level: str = ""
    technical_suggestion: str = ""
    behavioral_suggestion: str = ""
    confidence_suggestion: str = ""
    pick_best_practice: str = ""
    needs_deep_prep: bool = False
    final_plan: str = ""
    messages: Annotated[list, operator.add]=[]

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

def understand_urgency(state:BaseModel) -> dict:
      response = llm.invoke(
          f"You are a compassionate interview preparation assistant assistant. "
          f"A user says: '{state.job_level}'. "
          f"Acknowledge their feeling warmly in 1-2 sentences. "
          f"Then classify the severity as MILD, MODERATE, or HIGH in one word on a new line like: Severity: MILD"
    )
      return{
         "messages": [f"[understand_mood] {response.content}"]
   }

def suggest_preparation(state:BaseModel) -> dict:
      response = llm.invoke(
          f"You are a compassionate interview preparation assistant assistant. "
          f"Based on the user's urgency level '{state.urgency_level}', suggest specific preparation strategies in 2-3 sentences. "
          f"Focus on actionable steps they can take immediately."
    )
      return{
         "messages": [f"[suggest_preparation] {response.content}"]
   }

def suggest_technical(state:BaseModel) -> dict:
      response = llm.invoke(
          f"You are a compassionate interview preparation assistant. "
          f"Based on the user's job level '{state.job_level}', suggest specific technical topics they should focus on in 2-3 sentences."
    )
      return{
         "messages": [f"[suggest_technical] {response.content}"]
   }

def suggest_behavioral(state:BaseModel) -> dict:
      response = llm.invoke(
          f"You are a compassionate interview preparation assistant. "
          f"Based on the user's job level '{state.job_level}', suggest specific behavioral topics they should focus on in 2-3 sentences."
    )
      return{
         "messages": [f"[suggest_behavioral] {response.content}"]
   }    

def suggest_confidence(state:BaseModel) -> dict:
      response = llm.invoke(
          f"You are a compassionate interview preparation assistant. "
          f"Based on the user's urgency level '{state.urgency_level}', suggest specific confidence-building techniques in 2-3 sentences."
    )
      return{
         "messages": [f"[suggest_confidence] {response.content}"]
   }        

def pick_best_practice(state:BaseModel) -> dict:
      response = llm.invoke(
          f"You are a compassionate interview preparation assistant. "
          f"Based on the user's job level '{state.job_level}' and urgency level '{state.urgency_level}', pick the single most effective preparation practice for them and explain why in 2-3 sentences."
    )
      try:
        result = json.loads(response.content)
        needs_deep = result["needs_deep_prep"]
        reason = result["reason"]
      except (json.JSONDecodeError, KeyError):
        needs_deep = False
        reason = "Could not parse decision, defaulting to quick practice."

      return {
        "needs_deep_prep": needs_deep,
        "practice_reason": reason,
        "messages": [f"[pick_best_practice] deep_prep={needs_deep}"]
    }

def quick_prep(state:BaseModel) -> dict:
      response = llm.invoke(
        
          f"You are a compassionate interview preparation assistant. Based on the user's job level: '{state.job_level}' and urgency level '{state.urgency_level}'.\n\n"
          f"Based on these specialist suggestions, create a SHORT practice (under 5 minutes) "
          f"that combines the best elements:\n\n"
          f"TECHNICAL: {state.technical_suggestion}\n"
          f"BEHAVIORAL: {state.behavioral_suggestion}\n"
          f"CONFIDENCE: {state.confidence_suggestion}\n\n"
          f"Format it as a simple numbered list of steps. "
          f"Keep it warm, encouraging, and easy to follow. End with a kind closing line."
    )
      return{
        "final_plan": f"QUICK INTERVIEW PRACTICE (under 5 min)\n{'='*45}\n{response.content}",
        "messages": [f"[quick_prep] Generated quick practice"]
   }    


def deep_prep(state:BaseModel) -> dict:
      response = llm.invoke(
         
          f"You are a compassionate interview preparation assistant. Based on the user's job level: '{state.job_level}' and urgency level '{state.urgency_level}'.\n\n"
          f"Based on these specialist suggestions, create a DEEPER session (10-15 minutes) "
          f"that thoughtfully combines all three approaches:\n\n"
          f"TECHNICAL: {state.technical_suggestion}\n"
          f"BEHAVIORAL: {state.behavioral_suggestion}\n"
          f"CONFIDENCE: {state.confidence_suggestion}\n\n"
          f"Structure it in 3 phases: 1) PREPARE (5 mins), 2) PRACTICE (5-10 mins), 3) REFLECT (5 mins). "
          f"Give clear step-by-step instructions for each phase with timing. "
          f"Keep it warm and supportive. End with a kind closing message."
    )
      return{
         "final_plan": f"DEEP INTERVIEW SESSION (10-15 min)\n{'='*45}\n{response.content}",
         "messages": [f"[deep_prep] Generated deep session"]
   }    

def route_after_decision(state: InterviewAssistAgent) -> str:
    if state.needs_deep_prep:
        return "deep"
    else:
        return "quick"
graph = StateGraph(InterviewAssistAgent)

graph.add_node("understand_urgency", understand_urgency)
graph.add_node("suggest_preparation", suggest_preparation)
graph.add_node("suggest_technical", suggest_technical)
graph.add_node("suggest_behavioral", suggest_behavioral)
graph.add_node("suggest_confidence", suggest_confidence)

graph.add_node("pick_best_practice", pick_best_practice)
graph.add_node("quick_prep", quick_prep)
graph.add_node("deep_prep", deep_prep)

graph.add_edge(START, "understand_urgency")

graph.add_edge("understand_urgency", "suggest_preparation")
graph.add_edge("understand_urgency", "suggest_technical")
graph.add_edge("understand_urgency", "suggest_behavioral")
graph.add_edge("understand_urgency", "suggest_confidence")


graph.add_edge("suggest_preparation", "pick_best_practice")
graph.add_edge("suggest_technical", "pick_best_practice")
graph.add_edge("suggest_behavioral", "pick_best_practice")
graph.add_edge("suggest_confidence", "pick_best_practice")

graph.add_conditional_edges(
    "pick_best_practice",
    route_after_decision,
    {
        "quick": "quick_prep",
        "deep": "deep_prep",
    }
)

graph.add_edge("quick_prep", END)
graph.add_edge("deep_prep", END)

app = graph.compile()

def run_interview_assist(feeling: str):
    print("=" * 55)
    print("  INTERVIEW ASSISTANT PRACTICE SUGGESTER")
    print(f"  You said: \"{feeling}\"")
    print("=" * 55)

    result = app.invoke({
        "user_feeling": feeling,
        "messages": [],
    })

    print("\n" + "=" * 55)
    print("  YOUR PERSONALIZED PRACTICE")
    print("=" * 55)
    print(f"\n{result['final_plan']}")

    print("\n" + "-" * 55)
    print("  MESSAGE LOG")
    print("-" * 55)
    for msg in result["messages"]:
        print(f"  {msg}")

    return result

if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  INTERVIEW ASSISTANT SUGGESTER")
    print("=" * 55)
    print("\n  Tell me how you're prepared for the interview tomorrow and I'll suggest a")
    print("  personalized interview practice assistant just for you.")
    print("  Type 'quit' to exit.\n")

    while True:
        feeling = input("  How is your preparation going? > ").strip()

        if feeling.lower() in ("quit", "exit", "q"):
            print("\n  Take care of yourself. Goodbye!\n")
            break

        if not feeling:
            continue

        run_interview_assist(feeling)
        print("\n")


