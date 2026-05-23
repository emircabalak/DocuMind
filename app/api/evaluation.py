from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.agents.graph import RAGState, rag_graph
from app.evaluation.ragas_eval import run_ragas_evaluation

router = APIRouter(prefix="/evaluation")


class TestCase(BaseModel):
    question: str
    ground_truth: str


class EvaluationRequest(BaseModel):
    collection: str
    test_cases: List[TestCase]


@router.post("/run")
async def run_evaluation(req: EvaluationRequest):
    if not req.test_cases:
        raise HTTPException(status_code=400, detail="At least one test case required")

    questions, answers, contexts, ground_truths = [], [], [], []

    for tc in req.test_cases:
        state: RAGState = {
            "query": tc.question,
            "query_type": "",
            "collection": req.collection,
            "session_id": "",
            "conversation_history": "",
            "retrieved_docs": [],
            "is_relevant": False,
            "answer": "",
            "sources": [],
        }
        result = rag_graph.invoke(state)
        questions.append(tc.question)
        answers.append(result["answer"])
        contexts.append([doc.page_content for doc in result.get("retrieved_docs", [])])
        ground_truths.append(tc.ground_truth)

    metrics = run_ragas_evaluation(questions, answers, contexts, ground_truths)
    return {"metrics": metrics, "num_test_cases": len(req.test_cases)}
